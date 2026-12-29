"""Prepare versioned canonical datasets and frozen purchase-basket splits."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from recommender.config import ProjectConfig
from recommender.data.io import file_hash, publish, read_table, write_json
from recommender.data.schema import SCHEMA_VERSION
from recommender.data.split import (
    assign_basket_splits,
    assign_purchase_splits,
    build_validation_examples,
)
from recommender.data.synthetic import build_synthetic_events, build_synthetic_products
from recommender.data.uci import (
    build_events,
    build_products,
    filter_purchase_rows,
    read_uci_workbook,
)
from recommender.data.validation import clean_snapshot


def dataset_root(config: ProjectConfig) -> Path:
    return config.data_dir / "processed" / config.project_id


def load_source(config: ProjectConfig, stage: Path):
    source = config.dataset_source
    if source == "synthetic":
        products = build_synthetic_products()
        return (
            products,
            build_synthetic_events(products, seed=config.random_seed),
            {
                "data_origin": "synthetic",
                "seed": config.random_seed,
                "catalog": "fictional four-product coffee fixture",
                "timezone": "UTC",
            },
        )
    path = config.raw_file
    if path is None:
        raise ValueError("Dataset input path is required")
    if source == "uci_online_retail":
        checksum = file_hash(path)
        raw = read_uci_workbook(path)
        purchases = filter_purchase_rows(raw)
        products, events = build_products(purchases), build_events(purchases)
        labels = pa.table({"event_id": events["event_id"], "description": purchases.Description})
        pq.write_table(labels, stage / "line_descriptions.parquet")
        return (
            products,
            events,
            {
                "data_origin": "public_benchmark",
                "source_sha256": checksum,
                "citation": "Chen, D. (2015). Online Retail. UCI. doi:10.24432/C5BW33",
                "license": "CC BY 4.0",
                "timezone": "Europe/London",
                "currency": "GBP",
                "raw_rows": len(raw),
                "repeated_raw_lines_after_first": int(
                    raw.drop(columns="source_row").duplicated().sum()
                ),
                "filtered_source_rows": len(raw) - len(purchases),
            },
        )
    if source != "canonical_export":
        raise ValueError(f"Unsupported dataset source: {source}")
    manifest = json.loads(path.read_text())
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("project_id") != config.project_id
        or manifest.get("data_origin") != "application_export"
    ):
        raise ValueError(
            "Canonical export metadata does not match the configured project or schema"
        )

    def export_table(key: str):
        name = manifest.get(key)
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError(f"Expected a local filename for {key}")
        return pq.read_table(path.parent / name)

    return (
        export_table("catalog_file"),
        export_table("events_file"),
        {
            "data_origin": "application_export",
            "source_sha256": file_hash(path),
            "timezone": "UTC",
            "currency": manifest.get("currency"),
        },
    )


def prepare(config: ProjectConfig) -> Path:
    root = dataset_root(config)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        products, events, provenance = load_source(config, stage)
        clean_products, clean_events, issues, replays = clean_snapshot(products, events)
        quality = {
            "replayed_events": replays,
            "issue_counts": issues.reason.value_counts().to_dict(),
        }
        for name, original, clean in (
            ("products", products, clean_products),
            ("events", events, clean_events),
        ):
            positions = sorted(set(issues.loc[issues.table == name, "row_number"]))
            rejected = original.take(pa.array(positions, type=pa.int64()))
            # Quarantined rows may contain nulls in nominally required columns.
            rejected = rejected.cast(pa.schema([f.with_nullable(True) for f in rejected.schema]))
            pq.write_table(
                rejected.append_column("row_number", pa.array(positions, pa.int64())),
                stage / f"rejected_{name}.parquet",
            )
            quality[name] = {
                "input": original.num_rows,
                "accepted": clean.num_rows,
                "rejected": len(positions),
            }
            pq.write_table(clean, stage / f"{name}.parquet")
        issues.to_csv(stage / "issues.csv", index=False)
        write_json(stage / "quality.json", quality)
        result = publish(
            stage,
            root,
            {
                **provenance,
                "schema_version": SCHEMA_VERSION,
                "project_id": config.project_id,
                "source": config.dataset_source,
                "catalog_file": "products.parquet",
                "events_file": "events.parquet",
            },
        )
    write_json(config.report_dir / config.project_id / result.name / "quality.json", quality)
    return result


def split(config: ProjectConfig) -> Path:
    root = dataset_root(config)
    if not (root / "current.json").is_file():
        raise ValueError("Run prepare for this project before split")
    snapshot = root / json.loads((root / "current.json").read_text())["id"]
    manifest = json.loads((snapshot / "manifest.json").read_text())
    if manifest["source"] != config.dataset_source or manifest["project_id"] != config.project_id:
        raise ValueError("Prepared dataset differs from the configured source; run prepare")
    events = read_table(snapshot, "events.parquet", manifest)
    baskets = assign_basket_splits(
        events, validation_start=config.validation_start, test_start=config.test_start
    )
    labeled = assign_purchase_splits(events, baskets)
    split_root = snapshot / "splits"
    split_root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=split_root) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        counts = {}
        for name in ("train", "validation", "test"):
            part = labeled.filter(pc.equal(labeled["split"], name)).drop_columns(["split"])
            pq.write_table(part, stage / f"{name}.parquet")
            counts[name] = {"baskets": int((baskets.split == name).sum()), "events": part.num_rows}
        train = pq.read_table(stage / "train.parquet")
        seen = set(train["item_id"].unique().to_pylist())
        if manifest["source"] == "uci_online_retail":
            labels = read_table(snapshot, "line_descriptions.parquet", manifest).to_pandas()
            labels = labels.set_index("event_id").description
            frame = train.select(["event_id", "item_id"]).to_pandas()
            train_products = build_products(
                pd.DataFrame(
                    {
                        "StockCode": frame.item_id,
                        "Description": frame.event_id.map(labels),
                    }
                )
            )
            pq.write_table(train_products, stage / "train_products.parquet")
        candidates = pa.table({"item_id": pa.array(sorted(seen), type=pa.string())})
        pq.write_table(candidates, stage / "candidate_items.parquet")
        examples = build_validation_examples(labeled)
        boundaries = baskets.groupby("split").basket_time.min()
        validation_start = config.validation_start or boundaries["validation"]
        test_start = config.test_start or boundaries["test"]
        initial_count = len(examples)
        if initial_count:
            examples = examples.loc[examples.target_time >= validation_start].copy()
        examples["known_target_items"] = [
            [item for item in items if item in seen] for items in examples.target_items
        ]
        example_schema = pa.schema(
            [
                ("subject_id", pa.string()),
                ("basket_id", pa.string()),
                ("target_time", pa.timestamp("us", tz="UTC")),
                *(
                    (key, pa.list_(pa.string()))
                    for key in ("history_items", "target_items", "known_target_items")
                ),
            ]
        )
        pq.write_table(
            pa.Table.from_pandas(examples, schema=example_schema, preserve_index=False),
            stage / "validation_examples.parquet",
        )
        targets = int(examples.target_items.map(len).sum())
        covered = int(examples.known_target_items.map(len).sum())
        warm = int(examples.history_items.map(bool).sum())
        report = {
            "dataset_id": snapshot.name,
            "project_id": config.project_id,
            "partitions": counts,
            "validation_start": validation_start.isoformat(),
            "test_start": test_start.isoformat(),
            "candidate_items": len(seen),
            "validation_examples": len(examples),
            "targets_started_before_validation": initial_count - len(examples),
            "warm_examples": warm,
            "cold_examples": len(examples) - warm,
            "known_targets": covered,
            "unknown_targets": targets - covered,
            "target_coverage": covered / targets if targets else None,
        }
        write_json(stage / "split_report.json", report)
        result = publish(stage, split_root, report)
    write_json(
        config.report_dir / config.project_id / snapshot.name / result.name / "split_report.json",
        report,
    )
    return result
