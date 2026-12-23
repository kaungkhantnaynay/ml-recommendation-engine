import argparse
from pathlib import Path

from recommender.config import load_config


def check_config(config_path: Path) -> None:
    config = load_config(config_path)

    directories = [
        config.data_dir,
        config.artifact_dir,
        config.report_dir,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    print(f"Project: {config.project_id}")
    print(f"Dataset: {config.dataset_source}")
    print(f"Random seed: {config.random_seed}")
    print("Configuration check passed!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Product Recommendation Engine"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    check_parser = subparsers.add_parser(
        "check",
        help="Validate project configuration",
    )

    check_parser.add_argument(
        "--config",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if args.command == "check":
        try:
            check_config(args.config)
        except (ValueError, OSError) as error:
            parser.error(str(error))