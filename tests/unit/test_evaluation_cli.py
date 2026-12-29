import json
import sys
from pathlib import Path

import pytest

from recommender.cli import main


def test_validation_workflow_is_repeatable_and_holdout_free(tmp_path, monkeypatch, capsys):
    for setting in ("DATA", "ARTIFACT", "REPORT"):
        monkeypatch.setenv(f"RECOMMENDER_{setting}_DIR", str(tmp_path / setting.lower()))
    config = Path(__file__).resolve().parents[2] / "configs/beanco-demo.toml"

    def run(command, *args):
        monkeypatch.setattr(sys, "argv", ["recommender", command, "--config", str(config), *args])
        main()
        return Path(capsys.readouterr().out.strip())

    run("prepare")
    directory = run("split")
    # Removing these fixture files proves the baseline needs neither the holdout
    # nor the full pre-split events. Also withhold validation labels during fit.
    (directory / "test.parquet").unlink()
    (directory.parents[1] / "events.parquet").unlink()
    validation = directory / "validation_examples.parquet"
    saved = validation.rename(tmp_path / "held-validation.parquet")
    model_args = ("--model", "popularity")
    eval_args = (*model_args, "--split", "validation")
    with pytest.raises(SystemExit):
        run("evaluate", *eval_args)
    assert "Run train" in capsys.readouterr().err
    path = run("train", *model_args)
    original = path.read_bytes()
    assert run("train", *model_args).read_bytes() == original
    saved.rename(validation)
    report = json.loads(run("evaluate", *eval_args).read_text())
    replay = json.loads(run("evaluate", *eval_args).read_text())
    assert report.pop("duration_seconds") >= 0
    assert replay.pop("duration_seconds") >= 0
    assert report == replay
    assert report["split_id"] == directory.name
    assert report["dataset_id"] == directory.parents[1].name
    assert report["candidate_count"] == 4
    assert report["metrics"]["4"]["overall"]["evaluated_examples"] == 4
    assert report["metrics"]["4"]["overall"]["precision"] == 0.4375
    assert report["metrics"]["4"]["cold"]["evaluated_examples"] == 0
    with pytest.raises(SystemExit):
        run("evaluate", *model_args, "--split", "test")
    assert "invalid choice" in capsys.readouterr().err
