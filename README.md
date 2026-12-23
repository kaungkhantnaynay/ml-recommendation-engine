# Product Recommendation Engine

A reusable Python machine learning engine for product recommendations, designed to support e-commerce applications such as BeanCo.

## Current status

Project foundation complete. The package includes a TOML configuration loader, environment variable overrides, a command-line interface, and automated configuration tests. Dataset preparation and recommendation algorithms are upcoming.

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
