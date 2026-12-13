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
The default pilot selects these two identities. M5.2 also supports UPL and SHREECEM.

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

## M5.2 historical readiness

From backend with the existing virtual environment and populated M5.1 database,
run the first two commands to populate the additional data. The last is read-only.

```sh
python -m scripts.ingest_historical --index NIFTY_50 --membership scripts/m52_membership.csv --start 2014-09-01 --end 2024-10-31 --apply
python -m scripts.assess_historical --seed-calendar --recover-session
python -m scripts.assess_historical
```

Both membership files cite dated NSE notices. Removal dates are exclusive.
Knowledge begins the next local day. Shree Cement uses the amended entry date.
These four former members are a selected sample. Obtain a dated opening roster
and all ordinary and exceptional changes from [NSE Indices](https://niftyindices.com/offerings/data-subscription)
before attempting index-wide research.

Session evidence covers 1 January through 30 April 2024. The date list
records NSE EQ bhavcopies checked against [closures](https://nsearchives.nseindia.com/content/circulars/CMTR59722.pdf)
and the [Saturday session](https://nsearchives.nseindia.com/content/circulars/MSD60677.pdf).
The [20 January](https://archives.nseindia.com/content/historical/EQUITIES/2024/JAN/cm20JAN2024bhav.csv.zip)
and [2 March](https://archives.nseindia.com/content/historical/EQUITIES/2024/MAR/cm02MAR2024bhav.csv.zip)
bhavcopies fill Yahoo gaps only after checking adjacent prices and volume.
January 20 was a full Saturday session and January 22 was a closure. This is a
local basis check, not proof of the entire adjustment history. The 2025 holiday
seed does not establish historical session coverage.

READY requires independent daily roster and action review references, exact
50-name roster matches, verified sessions and every member eligible on every
requested session without integrity blockers. References are caller-supplied
attestations. Partial rows are diagnostic. Zero eligible rows means BLOCKED.
READY also requires at least 756 eligible development dates with labels realized
before 2024 and 126 eligible holdout dates. These are minimum protocol requirements.
They do not establish statistical power. Large moves are reported without trimming.
The LTIM/LTM rename preserves identity. Both the 20-session lookback and target
must stay within the configured economic history beginning 5 December 2022.
Earlier LTI prices stay in storage. Mindtree is not spliced into this series.

### Proposed M5.3 protocol (pending data)

Use the verified historical Nifty 50 from January 2015 through September 2024.
Reserve 2024 for final model evaluation. Exclude earlier labels realized in
2024 from development. Use the readiness gates above. After the close, compute
20-session return, return volatility and price/SMA. A common positive future
split factor cancels in these ratios and the 20-session forward price return.
Provider rounding, nonuniform revisions and unknown action publication times
remain limitations. Never reapply splits or include dividends in this target.
Reject absolute prices, SMA, ATR, band levels, volume and all other configurations
until separately validated. Normalization alone does not establish safety.

Use expanding chronological folds with 504 initial training sessions, 126
validation, 126 test and step 126. These are raw window sizes. M3 removes
dates before the preceding partition's last realization from the next window,
then embargoes two dates. With consecutive sessions and a 20-session target
this leaves 105 dates in each validation and test window. Retain earliest
overlapping test forecasts and fit preprocessing only on training rows.
Keep holdout rows out of all development folds. Freeze model, features,
hyperparameters and validation decisions before inspecting holdout outcomes.
Do not use holdout results to revise any choice. M5.2 builds diagnostic rows
only. A future evaluation runner must enforce this separation.
Use the sign of trailing 20-session return for regimes. Require three paired
names for daily Rank IC. Use 1,000 paired date-block draws, seed 0, 95%
intervals conditional on fitted forecasts, block length at least 20 and the
longest realization span. Pass verified SessionEvidence covering observations
and realizations to DateBlockBootstrapConfig(sessions=...). Require five
blocks and preserve gap safeguards.
The January through April calendar run cannot support this protocol.

### Restricted-universe acquisition pilot

Audit a separate cohort by enumerating the Nifty 50 additions announced in
scheduled NSE reviews with effective dates from 29 September 2017 through
31 December 2023. Take the first 20 distinct economic instruments in effective
date order, breaking same-day ties by the symbol in the original notice.
Freeze this list before the 2024 holdout. Activate each instrument only while
its membership is effective and known, including later exceptional exits.
Record missing data and unresolved identities without replacing those names
with survivors. This gives an entrant cohort with a known selection rule.
It does not represent the full index or its long-standing constituents.

The six acquired names are an acquisition pilot. The original four were
chosen retrospectively. HINDPETRO and BRITANNIA trace the 2017 entry and
the 2019 replacement notices. The cohort above has yet to be enumerated and
verified in full. Keep the existing 504/126/126 expanding windows, 126-session
step, purge, two-session embargo and independent 2024 holdout.

Local evidence in the ignored backend data directory includes the NSE Nifty
50 dates returned by `/api/historicalOR/indicesHistory` from 1 August 2017
through 31 October 2024. Requests used at most 63 calendar days per chunk
because the endpoint truncates long requests. For the diagnostic panel, use
these session dates plus the independently verified 2 March 2024 session,
which is absent from that response. The October tail supports 20-session
target realization for September observations. Use the existing M5.2
assessor and count development rows with realizations before 1 January 2024
separately from 2024 observations. The calendar file verifies sessions for
this pilot and does not establish a complete Nifty 50 opening roster.

## Reproducing M5.3 restricted development tests

Restore the original local PostgreSQL development snapshot in `stockvue.public`
including instrument UUIDs, point-in-time memberships, split-adjusted bars,
actions, quarantine and calendar records. Use the development settings above.
The runner uses a read-only transaction. Restore these licensed/local inputs
under ignored `backend/data/` from the same acquisition snapshot.

- `nse-index-session-dates-2017-08-01-to-2024-10-31.txt` contains ISO dates
  from NSE indicesHistory. Adding 2024-03-02 (NSE/MSD/60677) gives 1,798 sessions.
- `m53-split.json` contains 81 ordered Bajaj Finserv audit rows
  [ISO date, stored close string, adjustment factor, archive SHA-256].
  NSE/CMPT/53559 covers the combined split and bonus. Do not adjust again.

The two nse-restricted CSVs in backend/scripts record the frozen 15 entrants
and five event exclusions. run_m53.py pins their normalized hashes, the raw
calendar hash and canonical audit, development-panel and configuration hashes.
The September 2021 notice remains unverified and action coverage is incomplete.
Findings apply only to this cohort. Eligibility is counted through 2024-09-30.
Only targets realized before 2024 enter the experiment.

From the repository root with backend dependencies installed (reference Python
3.13.7, NumPy 2.5.3, SQLAlchemy 2.1.1), run

```powershell
cd backend
./.venv/Scripts/python.exe -m pytest tests/unit/test_m53.py
./.venv/Scripts/python.exe -m scripts.run_m53
```

The runner writes data/m53-freeze.json and data/m53-results.json. Compare the
printed results_hash with
`bf1abe2dd5eda635b370baefc094e7e527419f503a461721d50b17807ffb272e`.
The whole file includes elapsed time and has a variable checksum. Keep local
market data and forecasts private and observe provider redistribution terms.

## M6.1 development feature experiments

Use the M5.3 reproduction inputs and the same read-only development database.
From `backend`, run:

```powershell
./.venv/Scripts/python.exe -m scripts.run_m61
```

The runner checks the M5.3 development panel and audit fingerprints. It saves
`data/m61-freeze.json` before fitting and writes `data/m61-results.json` with
the matched baseline comparisons, diagnostics, and test forecasts. Both are
local artifacts. Inspect the printed design and results fingerprints when
reproducing a run. The original M5.3 artifacts are left intact.

A uses the original three columns, B uses the prespecified technical library,
and D adds the two cohort percentiles. The technical library uses 61 verified
bars ending at the observation close. The 14-period Wilder RSI and normalized
ATR use this bounded window, with 14 changes or ranges for their initial mean
and Wilder recursion thereafter. Price/SMA uses the existing ratio minus one.
A short-to-long SMA ratio is omitted because it is algebraically recoverable
from the two price/SMA columns. Missing bars, known exclusions and economic
history boundaries interrupt warm-up. Cohort ranks use 21 verified bars and
point-in-time membership independently of whether a peer has a future target.
Ties average their ranks and fewer than three valid peers makes a rank
unavailable. All candidates use the intersection of complete cases.

C is deferred. The frozen index evidence has session dates without verified
Nifty 50 closing levels matched to those dates. The 2024 holdout is reserved.
Development results reuse the previously examined restricted cohort and
periods. Nonuniform provider revisions and incomplete corporate action
verification remain limitations.

Reference design SHA-256:
`7a245e656e510479c4fff3c6385ccba48050b8576f96cad7f9e4521e4f2d1cba`.
Reference results SHA-256:
`40dc6c10dea16087ecda8af8e4697caeed1574253d535c9db83b720afc40feb1`.

## M6.2 nonlinear development experiments

From `backend`, restore the M5.3 inputs and the original local
`data/m61-results.json`, then run

```powershell
./.venv/Scripts/python.exe -m pip install ".[dev]"
./.venv/Scripts/python.exe -m scripts.run_m62
```

The runner verifies all three ordered development panel hashes and regenerates
the M6.1 references. A uses the original three features, B uses the 17 technical
features and D adds the two cohort ranks. The three CPU tree estimators use
seed 62 and one worker. Each family has three ordered candidates in
`app/services/prediction/tree_models.py`. The runner writes their settings and
library versions to `data/m62-freeze.json` before fitting. Each fold fits its
scaler and all candidates on training rows. Minimum validation RMSE selects
the retained fit, breaking ties by input order. Test and validation rows are
never used to refit it.

Native importance is normalized impurity reduction for Random Forest,
normalized average split gain for XGBoost and normalized total split gain
for LightGBM. Validation permutation importance is the mean increase in RMSE
over three seeded row permutations per column. It is descriptive and can
understate importance when features are correlated. Local
`data/m62-results.json` and `data/m62-summary.txt` record paired comparisons,
fold selections, timing and diagnostics. Runtime is outside the result hash.

On the 7,459 matched test observations across six folds, technical LightGBM
had the lowest nonlinear MAE (6.50324 pp) and RMSE (8.91742 pp). It improved
RMSE 4.32% over technical Ridge and 0.46% over the training mean. Zero return
remained lower at 8.89533 pp. None of the nine candidates beat zero on
pooled MAE or RMSE. Training-majority direction scored 58.61%. The results
are exploratory on the restricted cohort. The 2024 holdout remains reserved.

Design SHA-256: `3974ffe4ef8f588a7af01ee364d84ec43d6fd92fbdddb75f8acd397a6bb19d41`.
Results SHA-256: `55d5529fe1fab2a5f0fa4e91d939620f547f69ce5575b87e13d6a12d2baafe83`.
# M6.3 Fundamental analysis

The backend serves individual analyses at `GET /api/v1/fundamentals/stocks/{symbol}`
and the configured Nifty 50 roster at `GET /api/v1/fundamentals/nifty50`.
Requests read stored facts and need no customer input. A stock with missing data
still has a dashboard entry and explicit metric statuses. The roster date,
source and stale flag describe the configured snapshot. Metric responses identify
the input periods, sources, currencies and timestamps. `last_updated_at` is the
latest retained source observation time.

### Refresh from authorized inputs

From `backend`, apply the schema migration, configure `FUNDAMENTAL_ROSTER` and
schedule the refresh command in your deployment against the application database.
Use an authorized, regularly verified roster and authorized financial inputs.
The refresh processes all members, seeds missing security-master entries, reports
individual failures and exits nonzero when coverage is incomplete. It leaves the
last stored facts available when a refresh fails.

```powershell
./.venv/Scripts/python.exe -m alembic upgrade head
$env:FUNDAMENTAL_ROSTER = "data/fundamental_roster.json"
./.venv/Scripts/python.exe -m scripts.refresh_fundamentals --snapshots data/fundamentals
```

- The roster contains `as_of`, `source_url` and `members`. Each of its 50 rows
  requires `symbol`, `isin`, `name` and `sector` (`financial`, `non_financial`
  or `unknown`). The API flags a roster older than 14 days and the refresh declines
  to treat it as current. A missing roster produces an explicit unavailable response.
- Supply one JSON file named `<ISIN>.json` per instrument. Each contains `isin`,
  a timezone-aware `observed_at`, `scope: "consolidated"`, `units: "unscaled"`
  and a `facts` array. Each fact contains `metric`, decimal `value`, `period_end`,
  ISO currency code, `source_url` and `basis` (`quarter`, `annual` or `market`).
  Supply `fiscal_year` for statements and `fiscal_quarter` for quarterly facts.
  Quarter flows are discrete, so convert cumulative numbers only when the source
  figures are comparable. Supply `published_at` and `available_at` only when
  independently verified for that value and vintage. Market observations use
  their price date as `period_end`. Keep authorized snapshots under ignored `data/`.
- The normalized input names are `revenue`, `net_income` (attributable to common
  shareholders), `diluted_eps`, `operating_profit`, `ebit`, `ebitda`,
  `interest_expense`, `operating_cash_flow`, `capex` (positive cash outflow),
  `equity` (attributable common equity), `capital_employed`, `total_debt`,
  `current_assets`, `current_liabilities`, `market_cap` (common equity) and
  `enterprise_value`. `eps_basis` identifies a verified common split basis across
  comparison periods. Market cap and enterprise value require independent,
  date-aligned, source-attributed facts. The engine does not infer them from adjusted
  historical prices or present snapshots as a live feed.
- The refresh reads supplied files. Automated commercial acquisition or
  republication requires suitable source rights. See the
  [NSE terms](https://www.niftyindices.com/terms-of-use) and
  [Yahoo adapter terms](https://ranaroussi.github.io/yfinance/).

### Metric and assessment definitions

Growth is the percentage change from the corresponding prior-year quarter or
the immediately preceding quarter. A zero or negative base makes growth undefined.
Margins divide profit by revenue in the same statement. ROE and ROCE divide
profit and EBIT respectively by the mean of the current and year-earlier
equity or capital-employed balances. Debt-to-equity and current ratio use
same-date balances. Interest coverage divides EBIT by positive interest expense.
Free cash flow subtracts capital expenditures from operating cash flow.
Flow aggregates use a reported annual statement or four consecutive discrete
quarters ending at the latest statement. P/E uses common market cap over
annual or TTM attributable earnings. P/B uses common market cap over the
latest common equity. EV/EBITDA uses sourced enterprise value over annual or
TTM EBITDA. Market inputs older than seven days are unavailable. Currency or
period incompatibilities suppress the affected metrics.

The assessment checks signs against economic break-even. For non-financial
companies it checks revenue growth YoY, operating margin and operating cash
flow. For banks, insurers and other financial companies it checks net profit
growth YoY and ROE. Industrial leverage, operating and cash-flow measures that
lack comparable meaning for financial firms are marked not applicable. Strong
requires all applicable signals to be positive. Weak means all are zero or
negative. Mixed signals are Moderate. Missing required signals, an unknown sector,
or statements older than 180 days (quarter) or 450 days (annual) produce Insufficient
data. These assessments describe the reported business performance.

Historical consumers must use point-in-time reads. Unknown availability excludes
a snapshot fact from those reads. The repository retains one vintage per fact.
A revised snapshot is unavailable before ingestion of the revision, and a revision
without verified availability is excluded from historical snapshot reads. Earlier
vintages cannot be reconstructed from this store.

## M6.4 Technical, volume and market analysis

The read-only routes are `GET /api/v1/technical/stocks/{symbol}`,
`GET /api/v1/technical/nifty50` and `GET /api/v1/technical/market`.
Run the refresh from `backend` with the M6.3 `FUNDAMENTAL_ROSTER` configured.
Optional `market_sector` on each roster entry maps to a sector in the manifest.
The refresh reads existing PostgreSQL daily bars and writes local snapshots
under `TECHNICAL_CACHE` (default `data/technical`). Configure the same cache for
the API and refresh process. Requests perform local reads. A failed stock refresh
leaves its previous snapshot intact and contributes to a nonzero exit code.

```powershell
./.venv/Scripts/python.exe -m scripts.refresh_technical --manifest data/technical-inputs.json
```

The JSON manifest has a sorted, complete `sessions` list for the covered range,
including exceptional sessions, `calendar_source`, and a timezone-aware
`calendar_verified_at`. `stocks` maps ISINs to series evidence. Optional
`market` and `india_vix` entries identify the stored Nifty 50 and India VIX series,
and `sectors` maps sector names to their stored index series. Benchmark bars
must use registered NSE index instruments. India VIX is reported in index points
as context for implied volatility.

Each series needs `symbol`, `source_url`, a timezone-aware `verified_at`,
`start`, `through`, and a verified `price_basis` of `raw` or `split_adjusted`.
These fields certify the actual stored bars, including their economic continuity.
Set `start` after any incompatible predecessor history. Include unsafe sessions
in `excluded_sessions`. Supply `volume_shares_since` only for a verified
continuous span of unscaled traded-share counts. Use data authorized for your
deployment. The refresh does not collect external data and the application does
not bundle a current roster, calendar, prices or index data.

Analysis uses up to 121 contiguous sessions ending before the current India
calendar day. This conservative cutoff also covers exceptional close times.
Gaps, duplicate bars, incompatible bases and quarantined events interrupt the
window. Raw price windows restart at splits. Existing split-adjusted prices
are used as stored, and comparable volume always restarts at splits.
Snapshots are current observations on the verified stored vintage. Absolute
price indicators from today's adjusted history are unsuitable for reconstructing
older as-of signals without archived price vintages.

Bullish requires close > SMA20 > SMA50. Bearish requires close < SMA20 < SMA50.
Other orderings are Sideways and fewer than 50 usable sessions produce
Insufficient data. These are observed trends. EMA uses an SMA seed and
2/(period+1) smoothing. MACD is EMA12 minus EMA26 with an EMA9 signal.
RSI14 and ATR14 use the existing Wilder calculators, seeded within the available
window. Bollinger Bands use 20 closes and two population standard deviations.
Volatility is the unannualized population standard deviation of 20 daily returns.
Momentum is the 20-session close difference. Support and resistance are the
trailing 20-session low and high.

Relative volume compares the latest session to the preceding 20. The volume
trend compares the latest five to the preceding 20. Relative volume at least
1.5 or at most 0.5 is flagged as unusual. High volume confirms the direction
of a nonzero daily move. Relative performance subtracts the benchmark's
20-session price return over identical exchange dates, in percentage points.
A missing or stale benchmark leaves the comparison unavailable.

## M6.5 News and sentiment

From `backend`, configure the current M6.3 roster and run the following commands.
The optional sentiment dependencies run on CPU. Set `HF_HOME` consistently for
installation and refreshes if using a custom model cache. The first refresh
with eligible headlines can download the pinned weights. Subsequent refreshes
can omit `--download-model` and use the cached model.

```powershell
./.venv/Scripts/python.exe -m pip install ".[sentiment]"
./.venv/Scripts/python.exe -m scripts.refresh_news --days 7 --limit 75 --download-model
```

Schedule a single refresh worker per deployment. Each constituent receives one
GDELT DOC ArticleList query over 1–30 recent days, capped at 1–250 candidates.
Requests are spaced at least six seconds apart. HTTP 429 stops further requests
in that run. Company matching uses whole names, qualified tickers and optional
curated `news_aliases` on roster members. Use single-word aliases only where
unambiguous. The filter requires financial context and excludes headlines
matching multiple roster members. Publisher identity is reported as a domain.
GDELT monitoring time, first local discovery and classification time are distinct.
Publication time remains null when unknown. The worker uses metadata supplied by
GDELT and never visits publisher pages. Retain source attribution and article links.
[GDELT Project and terms](https://www.gdeltproject.org/about.html) ·
[ArticleList documentation](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/)

The local financial Transformer classifies English headlines. Its probabilities
refer to positive, negative and neutral language. Per-stock summaries count
unique classified articles and average their probabilities with a three-day
half-life, measured from publication or, when unknown, GDELT monitoring time.
The largest weighted probability determines the aggregate class. Weighted tone
is positive minus negative probability and ranges from −1 to +1. A summary
requires two distinct classified headlines, complete scoring of the eligible
set, and a successful refresh within 24 hours. This measures reported headline
tone. Syndication with rewritten titles can survive deduplication, and a
headline alone can omit financial context.
[MIT-licensed model and training sources](https://huggingface.co/arsentev-ai/finbert-alternative-financial-sentiment)

`GET /api/v1/news/stocks/{symbol}` returns source-linked headlines, their
class probabilities and the stock summary. `GET /api/v1/news/nifty50` returns
summaries for the configured roster. Both read atomic local snapshots from
`NEWS_CACHE` (default `data/news`). A failed refresh records its status and
retains previously verified results. Without prior scores, model failure still
allows discovered metadata to be displayed. Headline changes or a new model
revision require fresh inference. Rolling snapshots support current analysis.
Historical use requires a separately retained snapshot already available at
the evaluation cutoff.
