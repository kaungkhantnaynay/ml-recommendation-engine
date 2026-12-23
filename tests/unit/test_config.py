from pathlib import Path

import pytest

from recommender.config import load_config


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()

    file = config_dir / "benchmark.toml"

    file.write_text(
        """
[project]
id = "uci-retail"

[dataset]
source = "uci_online_retail"
raw_file = "raw/dataset.xlsx"

[paths]
data_dir = "data"
artifact_dir = "artifacts"
report_dir = "reports"

[training]
random_seed = 42
""",
        encoding="utf-8",
    )

    return file

def test_load_config(config_file: Path) -> None:
    config = load_config(config_file)

    assert config.project_id == "uci-retail"
    assert config.dataset_source == "uci_online_retail"
    assert config.random_seed == 42

def test_invalid_project_id(config_file: Path) -> None:
    content = config_file.read_text()
    content = content.replace("uci-retail", "Invalid Project")
    config_file.write_text(content)

    with pytest.raises(ValueError, match="Invalid project ID"):
        load_config(config_file)

def test_environment_override(
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RECOMMENDER_DATA_DIR", "custom-data")

    config = load_config(config_file)

    assert config.data_dir.name == "custom-data"
