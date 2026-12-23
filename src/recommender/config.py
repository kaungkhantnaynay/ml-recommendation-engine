import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    project_id: str
    dataset_source: str
    raw_file: Path
    data_dir: Path
    artifact_dir: Path
    report_dir: Path
    random_seed: int

def get_section(
    config: dict[str, object],
    name: str,
) -> dict[str, object]:
    section = config.get(name)

    if not isinstance(section, dict):
        raise ValueError(f"Missing or invalid section: {name}")

    return section


def require_text(section: dict[str, object], key: str) -> str:
    value = section.get(key)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid value: {key}")

    return value

def load_config(config_file: str | Path) -> ProjectConfig:
    config_path = Path(config_file).resolve()

    with config_path.open("rb") as file:
        config = tomllib.load(file)

    project = get_section(config, "project")
    dataset = get_section(config, "dataset")
    paths = get_section(config, "paths")
    training = get_section(config, "training")

    project_id = require_text(project, "id")

    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", project_id):
        raise ValueError("Invalid project ID")

    random_seed = training.get("random_seed")

    if (
        not isinstance(random_seed, int)
        or isinstance(random_seed, bool)
        or random_seed < 0
    ):
        raise ValueError("Random seed must be a non-negative integer")

    project_root = config_path.parent.parent

    data_dir = project_root / os.environ.get(
        "RECOMMENDER_DATA_DIR",
        require_text(paths, "data_dir"),
    )

    artifact_dir = project_root / os.environ.get(
        "RECOMMENDER_ARTIFACT_DIR",
        require_text(paths, "artifact_dir"),
    )

    report_dir = project_root / os.environ.get(
        "RECOMMENDER_REPORT_DIR",
        require_text(paths, "report_dir"),
    )

    return ProjectConfig(
        project_id=project_id,
        dataset_source=require_text(dataset, "source"),
        raw_file=data_dir / require_text(dataset, "raw_file"),
        data_dir=data_dir,
        artifact_dir=artifact_dir,
        report_dir=report_dir,
        random_seed=random_seed,
    )