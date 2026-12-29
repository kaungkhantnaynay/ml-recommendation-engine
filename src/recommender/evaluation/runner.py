"""Train and benchmark against one frozen Phase 1 split."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

from recommender.config import ProjectConfig
from recommender.data.io import file_hash, read_table, write_json
from recommender.data.pipeline import dataset_root
from recommender.evaluation.benchmark import evaluate_benchmark
from recommender.models.popularity import PopularityModel


def code_version() -> str:
    """Identify installed Python sources, including local uncommitted implementations."""
    package = Path(__file__).resolve().parents[1]
    files = {str(p.relative_to(package)): file_hash(p) for p in sorted(package.rglob("*.py"))}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def current_manifest(root: Path) -> tuple[Path, dict]:
    pointer = root / "current.json"
    if not pointer.is_file():
        raise ValueError(f"Missing {pointer}; run prepare and split first")
    version = json.loads(pointer.read_text()).get("id", "")
    if not isinstance(version, str) or not re.fullmatch(r"[0-9a-f]{64}", version):
        raise ValueError(f"Invalid snapshot pointer: {pointer}")
    directory = root / version
    manifest = json.loads((directory / "manifest.json").read_text())
    payload = {key: value for key, value in manifest.items() if key != "id"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    if manifest.get("id") != version or digest != version:
        raise ValueError(f"Manifest fingerprint mismatch: {directory}")
    return directory, manifest


@dataclass(frozen=True)
class FrozenSplit:
    path: Path
    manifest: dict
    dataset_id: str

    @classmethod
    def open(cls, config: ProjectConfig) -> "FrozenSplit":
        dataset, meta = current_manifest(dataset_root(config))
        path, manifest = current_manifest(dataset / "splits")
        if (
            meta["project_id"] != config.project_id
            or meta["source"] != config.dataset_source
            or manifest["project_id"] != config.project_id
            or manifest["dataset_id"] != dataset.name
        ):
            raise ValueError("Prepared dataset or split differs from the configured project")
        for key in ("validation_start", "test_start"):
            cutoff = getattr(config, key)
            if cutoff is not None and cutoff != datetime.fromisoformat(manifest[key]):
                raise ValueError("Configured cutoffs changed; run split first")
        return cls(path, manifest, dataset.name)

    def table(self, name: str):
        return read_table(self.path, name, self.manifest)

    def model_path(self, config: ProjectConfig) -> Path:
        return (
            config.artifact_dir
            / config.project_id
            / self.dataset_id
            / self.path.name
            / "popularity.json"
        )


def train(config: ProjectConfig) -> Path:
    frozen = FrozenSplit.open(config)
    # Popularity uses only catalog IDs. These IDs are derived entirely from training baskets.
    candidates = frozen.table("candidate_items.parquet")
    model = PopularityModel()
    model.fit(candidates, frozen.table("train.parquet"), config=config)
    path = frozen.model_path(config)
    write_json(
        path,
        {
            "model": "popularity",
            "project_id": config.project_id,
            "dataset_id": frozen.dataset_id,
            "split_id": frozen.path.name,
            "code_sha256": code_version(),
            "configuration": {
                "score": "distinct_purchase_baskets",
                "tie_break": "item_id_ascending",
                "fallback": "eligible_catalog_items_with_zero_count",
            },
            "basket_counts": model.basket_counts(),
        },
    )
    return path


def evaluate(config: ProjectConfig) -> Path:
    started = perf_counter()
    frozen = FrozenSplit.open(config)
    path = frozen.model_path(config)
    if not path.is_file():
        raise ValueError("Run train for the current dataset and split before evaluate")
    data = path.read_bytes()
    artifact = json.loads(data)
    if (
        artifact["project_id"],
        artifact["dataset_id"],
        artifact["split_id"],
        artifact["model"],
    ) != (config.project_id, frozen.dataset_id, frozen.path.name, "popularity"):
        raise ValueError("Model does not belong to this project and split")
    model = PopularityModel()
    candidates = frozenset(frozen.table("candidate_items.parquet")["item_id"].to_pylist())
    if candidates != artifact["basket_counts"].keys():
        raise ValueError("Model catalog differs from frozen training candidates")
    model.load_counts(artifact.pop("basket_counts"))
    results = evaluate_benchmark(
        model, frozen.table("validation_examples.parquet"), candidate_item_ids=candidates
    )
    report = config.report_dir / config.project_id / frozen.dataset_id / frozen.path.name
    report = report / "popularity-validation.json"
    write_json(
        report,
        {
            **artifact,
            "evaluation_code_sha256": code_version(),
            "model_sha256": hashlib.sha256(data).hexdigest(),
            "split": "validation",
            "validation_start": frozen.manifest["validation_start"],
            "test_start": frozen.manifest["test_start"],
            "candidate_count": len(candidates),
            "candidate_policy": "training_observed_items",
            "repeat_policy": "allow_previously_purchased_items",
            "unsupported_targets": "exclude_and_count",
            "metrics": {
                k: {name: asdict(result) for name, result in cohorts.items()}
                for k, cohorts in results.items()
            },
            "duration_seconds": perf_counter() - started,
        },
    )
    return report
