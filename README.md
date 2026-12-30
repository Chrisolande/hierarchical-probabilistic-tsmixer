<h1 align="center">Hierarchical Probabilistic TSMixer</h1>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.13%2B-3776ab?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-Inference%20Service-009688?logo=fastapi&logoColor=white" alt="FastAPI"></a>
  <a href="https://www.docker.com/"><img src="https://img.shields.io/badge/Docker-Slim%20Image-2496ed?logo=docker&logoColor=white" alt="Docker"></a>
  <a href="https://wandb.ai/olandechris-/tsmixer-m5/reports/TSMixer-M5-Test-WRMSSE-Optimization-Report--VmlldzoxNzY5MzQ3NA?accessToken=n6bpmf6yiadweiscxlo7ggks6p47i209dp6l1h59bmqr2gqxl2qdxufj9arh4uhw"><img src="https://img.shields.io/badge/W%26B-Report-ffbe00?logo=weightsandbiases&logoColor=black" alt="W&B Report"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e" alt="License"></a>
</p>

This project forecasts daily unit sales 28 days ahead for **30,490** Walmart product-store series (rolling up to **42,840** hierarchy nodes across stores, categories, and company totals) on the **M5** dataset. Because most item sales are sparse zeros with occasional spikes, it uses a **TSMixer** backbone with a **Negative Binomial** head to output a full predictive distribution (mean, dispersion, and `p10`/`p50`/`p90` quantiles) rather than a single point guess.

Preprocessing, scalers, and lookup tables are bundled with the trained checkpoint and served through a containerized **FastAPI** service with rolling-origin validation and Optuna hyperparameter search.

## Results (M5 Hierarchy)

| Metric | Value |
| --- | :---: |
| Test WRMSSE (42,840 nodes) | **`0.575`** |
| Validation WRMSSE | `0.64` |
| Bottom-level / total series | `30,490` / `42,840` |
| Lookback / forecast horizon | `35` days / `28` days |

Interactive training curves and optimization details are in the [W&B report](https://wandb.ai/olandechris-/tsmixer-m5/reports/TSMixer-M5-Test-WRMSSE-Optimization-Report--VmlldzoxNzY5MzQ3NA?accessToken=n6bpmf6yiadweiscxlo7ggks6p47i209dp6l1h59bmqr2gqxl2qdxufj9arh4uhw).

## Install

```bash
git clone https://github.com/Chrisolande/hierarchical-probabilistic-tsmixer.git
cd hierarchical-probabilistic-tsmixer
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

Place `calendar.csv`, `sell_prices.csv`, and `sales_train_evaluation.csv` under `data/m5/` (a subset is included in `data/m5_sample/` for tests and local runs).

## Use

### FastAPI Service

```bash
uvicorn hier_forecast.api.app:app --host 0.0.0.0 --port 8000
```

```bash
curl -s -X POST http://localhost:8000/v1/forecast \
  -H "Content-Type: application/json" \
  -d '{"as_of_date": "2011-04-01", "items": [{"store_id": "CA_1", "item_id": "HOBBIES_1_000_CA_1"}], "return_quantiles": true}'
```

Docs are served at `/scalar` and `/docs`. Health probes: `/health` and `/readyz`.

### Docker

```bash
docker build -t tsmixer-ext-hts:latest .
docker run -d -p 8000:8000 -e WANDB_API_KEY="your_key" --name tsmixer-ext-hts tsmixer-ext-hts:latest
```

## Reproducing

```bash
# 1. Export preprocessing bundle
python -c 'from hier_forecast.data_processing.bundle import save_preprocess_bundle; from hier_forecast.data_processing.pipeline import preprocess_m5; save_preprocess_bundle("artifact/", preprocess_m5("data/m5_sample", train_days=150))'

# 2. Run Optuna hyperparameter search
python -m hier_forecast.hparam_search

# 3. Tests & lint
uv run pytest tests/ -v && uv run ruff check hier_forecast tests
```

## License

Released under the [MIT License](LICENSE).
