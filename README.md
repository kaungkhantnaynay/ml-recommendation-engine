# Product Recommendation Engine

A reusable Python machine learning engine for product recommendations, designed to support e-commerce applications such as BeanCo.

## Current status

The engine prepares validated datasets and chronological purchase-basket splits. It accepts the UCI Online Retail workbook, a seeded fictional coffee-store fixture, and project-scoped canonical Parquet exports. The engine trains a basket-frequency popularity model and evaluates it on a frozen validation split.

## Technology stack

- Python 3.12 and uv
- NumPy, Pandas, SciPy, scikit-learn and PyArrow
- pytest and Ruff

## Getting started

Install the locked dependencies.

```bash
uv sync --locked
```

Validate the benchmark configuration and initialize local storage directories.

```bash
uv run recommender check --config configs/benchmark.toml
```

Show available commands.

```bash
uv run recommender --help
```

## Development checks

```bash
uv run pytest -v
uv run ruff check .
```

## Configuration

The benchmark configuration is in `configs/benchmark.toml`. It defines the project identifier, dataset source, storage paths and training seed. The directory variables documented in `.env.example` can override the storage paths when supplied to the process.

## Prepare and split a dataset

Start with the offline demo. It uses four fictional products, five shoppers and 30 purchase baskets.

```bash
uv run recommender prepare --config configs/beanco-demo.toml
uv run recommender split --config configs/beanco-demo.toml
```

For the public benchmark, extract `Online Retail.xlsx` to `data/raw/online-retail/` and repeat both commands with `configs/benchmark.toml`. The reference workbook SHA-256 is `43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d`. Source: D. Chen (2015), CC BY 4.0. [UCI Online Retail](https://doi.org/10.24432/C5BW33)

Each command prints its output directory. Under `data/processed/<project>/`, `current.json` selects a prepared dataset by its fingerprint. The snapshot includes canonical Parquet tables, rejected rows, issue reasons, a quality report and a checksum manifest. Its `splits/current.json` selects the partition set. Project-scoped JSON reports are also copied under `reports/`. Using the locked dependencies, identical inputs and settings reproduce the same published directories.

Each invoice stays together. The latest purchase time determines its partition using the two UTC cutoffs in the config. Validation examples use only completed earlier baskets from the same identified shopper. Anonymous baskets count toward popularity and basket totals. The candidate list uses products observed in training, retains repeat purchases and records unseen validation targets separately. The UCI training catalog derives descriptions exclusively from training lines. Holdout events are stored for final evaluation.

| Dataset | Products | Purchase events | Train / validation / test baskets |
| --- | ---: | ---: | ---: |
| UCI Online Retail | 3,907 | 527,682 | 13,841 / 2,966 / 2,966 |
| Fictional demo, seed 42 | 4 | 46 | 21 / 4 / 5 |

### Canonical application exports

Copy a project config, choose its project ID, set `dataset.source = "canonical_export"` and set `dataset.raw_file` to a manifest path relative to the data directory. Place the two canonical Parquet files beside that manifest. It must contain `project_id`, `schema_version` (1), `data_origin` ("application_export"), `catalog_file` and `events_file`. File schemas are defined in `src/recommender/data/schema.py`. Set UTC split cutoffs appropriate for the export. The same prepare and split commands apply. For application metadata used in a historical model, supply an as-of catalog appropriate to the training cutoff.

## Train and evaluate the popularity baseline

After preparing and splitting the project, run:

```bash
uv run recommender train --config configs/benchmark.toml --model popularity
uv run recommender evaluate --config configs/benchmark.toml --model popularity --split validation
```

Use `configs/beanco-demo.toml` for the four-product fixture. Both commands print the output path. Training writes distinct training-basket counts per item to a project-, dataset- and split-scoped JSON artifact. Higher counts rank first; equal counts use ascending item ID. Eligible catalog items with no observed purchases receive score zero. Seed items and explicit exclusions are omitted; earlier purchases remain eligible for repeat recommendations.

Evaluation writes `popularity-validation.json` in the corresponding report directory. The report includes the artifact fingerprint, source-code fingerprints, frozen cutoffs, candidate policy, execution time and metrics at 4, 5 and 10 for overall, warm and cold baskets. A warm basket has prior customer history. Metrics average over baskets with at least one training-eligible target. Coverage counts distinct recommended products across that same population.

On the UCI validation split, 2,792 of 2,830 baskets had an eligible target. At four recommendations, the baseline achieved 7.20% precision, 1.64% recall and 0.0757 NDCG. It showed four distinct products out of 3,718 candidates. These validation figures are the reference for comparing later models.
