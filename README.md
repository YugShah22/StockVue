# AI Multi-Factor Stock Intelligence & Portfolio Decision-Support System

A production-oriented AI platform combining verified market data, quantitative factor analysis, multi-model ML/DL/NLP predictions, and a risk-gated portfolio decision engine for equity markets.

> **Status**: Phase 1 — Project Skeleton  
> The backend compiles and serves a health endpoint. All domain, service, and API layers are scaffolded and ready for implementation.

---

## Architecture

See [`docs/architecture.md`](docs/architecture.md) for the complete approved Phase 0 architecture, including system diagrams, domain boundaries, database entity map, API contract map, and the full Phase 1–16 implementation roadmap.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.12, FastAPI |
| Database | PostgreSQL (Supabase-hosted) — Phase 2 |
| ORM | SQLAlchemy 2.x + Alembic — Phase 2 |
| ML | NumPy, Pandas, scikit-learn, XGBoost, LightGBM, PyTorch — Phase 5 |
| NLP | HuggingFace, FinBERT — Phase 5 |
| Quant | SciPy, CVXPY — Phase 7 |
| Frontend | Next.js, TypeScript, Tailwind CSS — Phase 15 |
| Container | Docker, Docker Compose |
| CI | GitHub Actions |

---

## Repository Structure

```
ai-stock-system/
├── backend/
│   ├── app/
│   │   ├── main.py          ← FastAPI entrypoint
│   │   ├── core/            ← Config, logging, exceptions, constants
│   │   ├── domain/          ← Entities, enums, interfaces, value objects
│   │   ├── infrastructure/  ← DB, providers, repositories, messaging
│   │   ├── services/        ← Business logic implementations
│   │   ├── application/     ← Use-case orchestrators
│   │   └── api/             ← Routes, schemas, middleware
│   ├── tests/
│   ├── scripts/
│   ├── Dockerfile
│   └── pyproject.toml
├── docker/
│   └── docker-compose.yml
├── docs/
│   └── architecture.md
└── .github/workflows/ci.yml
```

---

## Development Setup

### Prerequisites

- Python 3.12
- Docker Desktop
- Git

### Local (without Docker)

```bash
# Clone
git clone https://github.com/<org>/ai-stock-system.git
cd ai-stock-system/backend

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# Install dependencies (including dev tools)
pip install -e ".[dev]"

# Copy env template
cp ../.env.example .env

# Run the server
uvicorn app.main:app --reload --port 8000
```

The API will be available at: http://localhost:8000  
Interactive docs: http://localhost:8000/docs  
Health check: http://localhost:8000/health

### Docker

```bash
cd docker
docker compose up --build
```

---

## Running Tests

```bash
cd backend

# Unit tests only (Phase 1)
pytest tests/unit/ -v

# Lint
ruff check .

# Format check
ruff format --check .

# Type check
mypy app/
```

---

## Prediction research (M4)

Use `PredictionResearchService.run(panel, walk_forward)` to evaluate zero-return,
training-mean, OLS and ridge against a common M2 panel. Pass prespecified model
instances to set parameters such as ridge alpha. The returned report retains
the original M3 experiment reports, including fold boundaries, fitted
preprocessing, feature/target definitions, universe and software versions.
Execution order, computed metrics and seeded intervals are reproducible for the
same inputs and software. M3 run IDs and timestamps identify individual runs.

Paired metrics use the same instrument/date rows for both predictions and verify
fold, realized return, realization date and regime metadata. Coverage is measured
against the union of observation keys and includes absent or undefined predictions.
MAE, RMSE and directional accuracy differences subtract reference from model.
Negative error differences and positive accuracy, Rank IC, relative improvement
and reference-relative R² favor the model on the matched sample only. Missing
forecasts can change that sample across comparisons.
Relative error improvement is `1 - error_model / error_reference`.
Reference-relative out-of-sample R² is `1 - SSE_model / SSE_reference` on the
paired sample, distinct from M3's actual-mean-centered regression R². Zero
denominators yield undefined values. Rank IC differences average daily
cross-sectional Spearman differences over dates where both values are defined.

Temporal summaries report chronological fold boundaries, paired counts, medians
and interquartile ranges. The fraction outperforming and best/worst folds use
paired MAE. Per-fold summaries can share dates when evaluation windows overlap.
Aggregate results use the configured M3 overlap policy. Supply M3's
`TrailingReturnRegimeClassifier` to include causal regime comparisons. The
configurable regime date floor is a descriptive reporting threshold.

`PredictionResearchService.ablate` accepts named `subsets` and `exclude_groups`
of exact panel column names. Variants project columns from the full panel's
complete cases and reuse its regime labels, targets, universe, rows and fold
schedule. This measures the effect of dropping predictors on those rows. It
does not estimate whether a smaller feature set would recover rows discarded
when the original panel was built. Prespecify variants or reserve a separate
evaluation period before using results to choose a feature set.

Uncertainty uses a seeded moving-block percentile bootstrap over chronological
panel observation and realization dates within the evaluation span. Each
sampled date keeps its entire paired cross-section. MAE and RMSE differences
retain row weighting, while Rank IC differences weight eligible dates equally.
The default block length covers at least the target horizon and the longest
observed realization span on this date grid. Set the block length, draw count,
seed and interval level through `DateBlockBootstrapConfig`. At least five
block lengths of eligible dates are required for an interval. An interval is
withheld if its metric has gaps on the evaluation grid or a weekday is missing
between grid dates. Without an exchange calendar this conservative check also
flags weekday holidays. Intervals are
descriptive, conditional on the fitted forecasts and available dates. They
assume dependence is reasonably local in time and do not account for model
selection, refitting, structural breaks or dependence extending beyond blocks.

## Historical data import (M5.1)

From `backend`, plan the pilot import with:

```powershell
.\.venv\Scripts\python.exe -m scripts.ingest_historical --index NIFTY_50 --start 2014-09-01 --end 2024-10-31
```

Add `--apply` to write to the migrated local `stockvue` development database.
The date flags are inclusive for daily bars and actions and include warm-up
history where the provider offers it. Membership transitions load as a whole
to preserve complete add/remove pairs. An interrupted market-data import can
be rerun with the same parameters. The ingestion audit keeps each attempt.

The pilot CSV records two verified former constituents, DIVISLAB and LTIM,
with source links for both entry and exit. Its knowledge timestamps are the
start of the next day in India after the dated announcement, a conservative
cutoff derived from date-only documents. The CSV retains the historical LTIM
symbol. The import resolves it to LTM under the same ISIN using
[NSE/CML/72948](https://nsearchives.nseindia.com/content/circulars/CML72948.pdf).
The pilot security master accepts only these two verified identities.

The LTM series includes predecessor Larsen & Toubro Infotech. The
[merger report](https://www.ltimindtree.com/annual-report-html-2023/pdf/LTIMindtree_Stats.pdf)
dates the merger to November 14, 2022 and listing of the new shares to
December 5, 2022. Treat earlier observations separately. For combined-company
research, start feature warm-up on or after December 5 and exclude windows
crossing the restructuring. The archived series retains predecessor rows.

Yahoo Finance daily bars are split-adjusted even with `auto_adjust=False`.
The import preserves the provider's price basis and uses the matching
split-adjusted cash dividends. Publication timestamps for those actions and
complete coverage of bonuses, mergers and delistings are unavailable through
this adapter. Run timestamps record when the data was fetched.
Later splits can rescale earlier price levels, volumes and absolute indicators.
Scale-invariant returns cancel a common factor, but historical levels require
as-traded prices or a verified reconstruction of the observation-date basis.

The holiday seed contains the 13 regular full-day closures in
[NSE/CMTR/65587](https://nsearchives.nseindia.com/content/circulars/CMTR65587.pdf).
The October 21 Muhurat session is omitted from the closure seed. The seed
does not establish a complete trading-session calendar or cover all special
sessions and amendments. The pilot also lacks the January 2015 constituent
snapshot and full membership history. It is insufficient for full-universe
point-in-time research.

## Implementation Phases

| Phase | Name | Status |
|---|---|---|
| 0 | Architecture & Planning | ✅ Complete |
| 1 | Foundation & Skeleton | ✅ Complete |
| 2 | Database Layer | ✅ Complete |
| 3 | Data Ingestion | ✅ Complete |
| 4 | Factor & Feature Engine | 🔲 Not started |
| 5 | ML Model Foundation | 🔲 Not started |
| 6 | Prediction & Explainability | 🔲 Not started |
| 7 | Risk & Portfolio Engines | 🔲 Not started |
| 8 | Decision Engine | 🔲 Not started |
| 9 | Backtesting | 🔲 Not started |
| 10 | Paper Trading | 🔲 Not started |
| 11 | Real-Time & Alerts | 🔲 Not started |
| 12 | Model Monitoring | 🔲 Not started |
| 13 | API Layer | 🔲 Not started |
| 14 | Security & Auth | 🔲 Not started |
| 15 | Frontend | 🔲 Not started |
| 16 | Production Hardening | 🔲 Not started |

---

## Important Design Principles

- **LLMs explain quantitative outputs — they do not generate numerical signals.**
- **Prediction ≠ certainty. Signal ≠ automatic trade.**
- **All historical research uses point-in-time data (no look-ahead bias).**
- **Every prediction is traceable to its data source, model version, and feature version.**
- **The system is not coupled to any single data provider, ML model, or database.**
"# StockVue" 
