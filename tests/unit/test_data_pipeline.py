import json
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from recommender.cli import main
from recommender.config import load_config
from recommender.data.pipeline import prepare, split
from recommender.data.schema import EVENT_SCHEMA, PRODUCT_SCHEMA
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

ROOT = Path(__file__).resolve().parents[2]


def test_uci_workbook(tmp_path):
    rows = pd.read_csv(
        ROOT / "tests/fixtures/retail.csv",
        dtype={"StockCode": "string"},
        parse_dates=["InvoiceDate"],
    )
    workbook = tmp_path / "input.xlsx"
    rows.to_excel(workbook, index=False)
    purchases = filter_purchase_rows(read_uci_workbook(workbook))
    products = build_products(purchases)
    events = build_events(purchases)
    assert products["item_id"].to_pylist() == ["001", "002"]
    assert events["event_id"].to_pylist() == [f"uci-retail-line-{n}" for n in (2, 3, 4)]
    assert events["occurred_at"][0].as_py() == datetime(2011, 6, 1, 9, tzinfo=UTC)
    assert events["subject_id"].null_count == 1


def test_quarantine_and_replays():
    catalog = build_synthetic_products().to_pylist()
    catalog[1]["price"] = "-1"
    catalog[2]["name"] = " "
    products = pa.Table.from_pylist(catalog, schema=PRODUCT_SCHEMA)
    first = {
        "event_id": "e",
        "subject_id": None,
        "item_id": catalog[0]["item_id"],
        "event_type": "purchase",
        "quantity": 1,
        "basket_id": "a",
        "occurred_at": datetime(2020, 1, 1, tzinfo=UTC),
    }
    conflict = dict(first, event_id="conflict")
    rows = [
        first,
        first,
        conflict,
        dict(conflict, quantity=2),
        conflict,
        dict(first, event_id="bad-ref", item_id=catalog[1]["item_id"]),
    ]
    accepted, events, issues, replays = clean_snapshot(
        products, pa.Table.from_pylist(rows, schema=EVENT_SCHEMA)
    )
    assert accepted.num_rows == 2
    assert events["event_id"].to_pylist() == ["e"]
    assert replays == 1
    assert set(issues.loc[issues.table == "events", "row_number"]) == {2, 3, 4, 5}
    assert set(issues.reason) == {
        "invalid_price",
        "invalid_name",
        "duplicate_event_id",
        "unknown_item_id",
    }


def test_overlapping_and_tied_orders():
    rows = []
    for basket, minute, item in [
        ("a", 0, "a"),
        ("b", 2, "b"),
        ("b", 4, "c"),
        ("c", 3, "d"),
        ("d", 4, "e"),
        ("e", 5, "a"),
        ("f", 6, "f"),
    ]:
        rows.append(
            {
                "event_id": str(len(rows)),
                "event_type": "purchase",
                "quantity": 1,
                "basket_id": basket,
                "subject_id": "u",
                "item_id": item,
                "occurred_at": datetime(2020, 1, 1, 0, minute, tzinfo=UTC),
            }
        )
    events = pa.Table.from_pylist(rows, schema=EVENT_SCHEMA)
    baskets = assign_basket_splits(
        events, validation_start=rows[1]["occurred_at"], test_start=rows[-1]["occurred_at"]
    )
    examples = build_validation_examples(assign_purchase_splits(events, baskets)).set_index(
        "basket_id"
    )
    assert examples.loc["c", "history_items"] == ("a",)
    assert examples.loc["d", "history_items"] == ("a", "d")
    assert examples.loc["e", "history_items"] == ("a", "d", "b", "c", "e")
    assert "f" not in examples.index


def test_demo_cli_and_repeatable_snapshots(tmp_path, monkeypatch):
    monkeypatch.setenv("RECOMMENDER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RECOMMENDER_REPORT_DIR", str(tmp_path / "reports"))
    path = ROOT / "configs/beanco-demo.toml"
    config = load_config(path)
    for action in ("prepare", "split"):
        monkeypatch.setattr(sys, "argv", ["recommender", action, "--config", str(path)])
        main()
    snapshot = prepare(config)
    partition = split(config)
    assert prepare(config) == snapshot
    assert split(config) == partition
    report = json.loads((partition / "split_report.json").read_text())
    assert report["partitions"]["train"] == {"events": 32, "baskets": 21}
    assert report["validation_examples"] == 4
    assert report["unknown_targets"] == 0
    assert pq.read_table(partition / "test.parquet").num_rows == 7
    (snapshot / "events.parquet").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Checksum"):
        split(config)


def test_canonical_import(tmp_path):
    config = replace(
        load_config(ROOT / "configs/beanco-demo.toml"),
        dataset_source="canonical_export",
        data_dir=tmp_path,
        report_dir=tmp_path,
        raw_file=tmp_path / "export.json",
    )
    fixture = json.loads((ROOT / "tests/fixtures/canonical_catalog.json").read_text())
    catalog = pa.Table.from_pylist(fixture, schema=PRODUCT_SCHEMA)
    events = build_synthetic_events(catalog, seed=42)
    pq.write_table(catalog, tmp_path / "products.parquet")
    pq.write_table(events, tmp_path / "events.parquet")
    metadata = {
        "project_id": config.project_id,
        "schema_version": 1,
        "data_origin": "application_export",
        "catalog_file": "products.parquet",
        "events_file": "events.parquet",
    }
    config.raw_file.write_text(json.dumps(metadata))
    snapshot = prepare(config)
    assert pq.read_table(snapshot / "events.parquet").equals(events)
    assert (split(config) / "validation_examples.parquet").is_file()
    metadata["project_id"] = "another-store"
    config.raw_file.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="project"):
        prepare(config)


def test_uci_training_catalog_uses_only_pre_cutoff_descriptions(tmp_path):
    config = replace(
        load_config(ROOT / "configs/benchmark.toml"),
        data_dir=tmp_path,
        report_dir=tmp_path / "reports",
        raw_file=tmp_path / "retail.xlsx",
        validation_start=datetime(2011, 6, 2, 0, tzinfo=UTC),
        test_start=datetime(2011, 6, 3, 0, tzinfo=UTC),
    )
    rows = pd.DataFrame(
        {
            "InvoiceNo": ["100", "101", "101", "102"],
            "StockCode": ["001", "001", "002", "001"],
            "Description": ["Original", "Changed", "New product", "Changed"],
            "Quantity": [1, 1, 1, 1],
            "CustomerID": ["u1"] * 4,
            "UnitPrice": [2] * 4,
            "InvoiceDate": pd.to_datetime(
                ["2011-06-01 10:00", "2011-06-02 10:00", "2011-06-02 10:00", "2011-06-03 10:00"]
            ),
        }
    )
    rows.to_excel(config.raw_file, index=False)
    snapshot = prepare(config)
    out = split(config)
    assert pq.read_table(snapshot / "products.parquet")["name"].to_pylist()[0] == "Changed"
    assert pq.read_table(out / "train_products.parquet")["name"].to_pylist() == ["Original"]
    example = pq.read_table(out / "validation_examples.parquet").to_pylist()[0]
    assert example["target_items"] == ["001", "002"]
    assert example["known_target_items"] == ["001"]
    assert example["history_items"] == ["001"]
