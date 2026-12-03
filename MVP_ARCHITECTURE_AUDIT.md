# StockVue M0 — MVP Architecture & Data Readiness Audit

**Audit Date:** 2026-12-03  
**Repository State:** Commit `fb9e406` (`feat: Phase 5.5.3 - implement walk-forward validation`), clean working tree  
**Scope:** Complete codebase, database schema, data-provider, ML-pipeline, and product-readiness audit for transitioning StockVue to a Nifty 50 daily/EOD MVP decision-support platform.

---

## 1. Executive Summary

StockVue currently possesses a disciplined, strongly typed, well-tested **single-instrument quantitative research kernel**, NOT an end-to-end equity advisory or portfolio platform.

Across [`backend/app/`](backend/app/), the repository implements:
- A clean domain + repository + PostgreSQL/Alembic persistence layer for companies, exchanges, instruments, historical symbol changes, market holidays, daily/bar OHLCV data, point-in-time fundamental records, corporate actions, and ingestion run audits (9 tables across 6 migrations).
- Development-grade Yahoo Finance adapters (`YFinanceMarketDataProvider`, `YFinanceFundamentalsProvider`).
- Pure domain calculators for 5 technical indicators (`return`, `sma`, `rsi`, `atr`, `bollinger_bands`), split-adjustment (`AdjustedPriceService`), and forward/total-return targets (`ForwardReturnCalculator`, `TotalReturnCalculator`).
- A point-in-time single-instrument dataset builder (`DatasetBuilder`), chronological splitters (`DatasetSplitter`, `WalkForwardSplitter`), NumPy boundary validation (`ml_dataset_adapter.py`), and leakage-safe feature scaling (`StandardScaler`).
- 794 automated tests (749 unit/contract/financial + 45 PostgreSQL integration tests).

However, **none of the layers required for a usable Nifty 50 MVP exist yet**, and several critical engineering gaps block both predictive validation and product usage:
1. **Zero Universe & Multi-Instrument Support:** Every ML contract (`FeatureMatrix`, `DatasetBuilder`, `DatasetSplitter`, `WalkForwardSplitter`) is strictly single-instrument (`instrument_id: UUID`) and rejects duplicate `observation_date` rows. There is no `index_constituents` model or Nifty 50 membership history, exposing historical multi-year backtests to **survivorship bias**.
2. **Broken Data Plumbing Between Existing Components:**
   - `YFinanceFundamentalsProvider` only fetches annual income statements (`freq="yearly"`), omits balance sheet/cash-flow/valuation items, and leaves `published_at=None` and `available_at=None`—making every ingested record **invisible** to `PostgresFundamentalRecordRepository.get_as_of()`, which filters `available_at IS NOT NULL AND available_at <= as_of`.
   - There is **no corporate-action provider or ingestion service**; `AdjustedPriceService` and `TotalReturnCalculator` rely on `corporate_actions` rows that nothing populates.
   - `DatasetBuilder.build_dataset()` passes **raw unadjusted** `MarketBar` slices into `FeatureCalculationContext`, so technical features (`return`, `sma`, `rsi`, `atr`, `bollinger_bands`) are corrupted across stock splits even when `corporate_actions` exist.
   - Zero fundamental feature calculators exist (`FeatureCalculationContext.fundamentals` is never populated by `DatasetBuilder`).
3. **Zero Predictive Models, Evaluation, Sentiment, Portfolio, API, or Frontend:**
   - `backend/app/api/__init__.py` and `backend/app/application/__init__.py` are empty; `backend/app/main.py` serves only `GET /health`.
   - No `frontend/` directory exists (`Next.js` in `README.md` is unstarted).
   - No news/sentiment schema or ingestion, no Ridge/baseline model trainer or cross-sectional IC evaluator, no recommendation/calibration gate, and no paper portfolio tables or execution services exist.

**Architectural Verdict:** Do not rewrite the existing single-instrument domain and preprocessing kernel—it has strong invariants and numerical validation. Instead, extend it cleanly with a **multi-instrument point-in-time panel layer**, fix the corporate-action and PIT-fundamental data ingestion gaps, validate whether simple cross-sectional signals (including Ridge Regression vs Zero Return, Historical Mean, and Momentum) actually have out-of-sample cross-sectional IC on Nifty 50 before enabling calibrated prediction strength claims, and only then expose Recommendations, Capital Allocation, Paper Portfolio, and a focused Next.js UI.

---

## 2. Existing Implementation Inventory

### 2.1 Configuration, Infrastructure & Repository Hygiene
| Component | Actual File(s) | Current Behavior & Evidence | Readiness Verdict |
|---|---|---|---|
| **App Entrypoint** | `backend/app/main.py` | FastAPI factory `create_app()` with `/health` only. No CORS, no domain routers, no DB lifespan wiring. | Skeleton only |
| **Settings** | `backend/app/core/config.py`, `.env.example` | `Settings` loads `database_url` defaulting to `postgresql+psycopg://stockvue:stockvue@localhost:5432/stockvue`. No provider keys, LLM keys, or test DB separation. | Minimal dev config |
| **Constants & Errors** | `backend/app/core/constants.py`, `backend/app/core/exceptions.py` | Defines `IST = ZoneInfo("Asia/Kolkata")`, `MAX_POSITION_WEIGHT = 0.20`, `STRENGTH_*`, `QUALITY_*`, and `BaseDomainError` hierarchy (`DataQualityError`, `PredictionError`, `PortfolioError`, etc.). | Reusable |
| **Docker & CI** | `docker/docker-compose.yml`, `.github/workflows/ci.yml` | `docker-compose.yml` has `postgres` and `redis` commented out. CI runs `ruff check .`, `ruff format --check .`, `mypy app/`, and `pytest tests/unit/ -v` (integration tests not run in CI). | Dev-only; CI skips integration tests |
| **Repo Artifacts / Docs** | `README.md`, `docs/architecture.md`, `backend/psql`, `backend/python`, `backend/ruff` | `README.md` still claims "Phase 1 — Project Skeleton". Three 0-byte tracked files (`backend/psql`, `backend/python`, `backend/ruff`) sit in `backend/`. | Stale docs / minor hygiene debt |

### 2.2 Database Models & Migrations (`backend/alembic/versions/` & `backend/app/infrastructure/database/`)
All 9 tables are registered via `backend/app/infrastructure/database/registry.py` and backed by 6 Alembic revisions (`a4a086de3451` through `c5b169a9b0c2`):

| Table | Model & Repository | Key Constraints & Capabilities | Gaps / Limitations |
|---|---|---|---|
| `companies` | `CompanyModel`, `PostgresCompanyRepository` | `company_id`, `name`, `legal_name`, `country`. | No NSE sector/industry classification (`NIC` / Nifty sector). |
| `exchanges` | `ExchangeModel`, `PostgresExchangeRepository` | `exchange_id`, unique `code` (`NSE`/`BSE`), `timezone`. | Adequate for EOD MVP. |
| `instruments` | `InstrumentModel`, `PostgresInstrumentRepository` | `symbol`, `isin` (validated format), `asset_type`, `status`, `is_primary_listing`. | `is_primary_listing` hardcoded `True` on save; `symbol` not unique per exchange at DB level; no listing/delisting dates. |
| `instrument_history` | `InstrumentHistoryModel`, `PostgresInstrumentHistoryRepository` | Tracks historical ticker/exchange changes (`effective_from`, `effective_to`, `reason`) and `get_active_at()`. | Tracks symbol renames only—NOT Nifty 50 index membership. |
| `market_holidays` | `MarketHolidayModel`, `PostgresMarketHolidayRepository` | Unique `(exchange_id, holiday_date)`, `session_type` (`full_day`, `half_day`, `early_close`). | Must be seeded with NSE holidays per year (including historical years). |
| `market_bars` | `MarketBarModel`, `PostgresMarketBarRepository` | `Numeric(18, 6)` OHLC, `Numeric(24, 6)` volume, unique `(instrument_id, timestamp)`, `pg_insert` bulk upsert. | No `interval` column (assumes single bar series/daily); queries only single `instrument_id` at a time. |
| `fundamental_records` | `FundamentalRecordModel`, `PostgresFundamentalRecordRepository` | `Numeric(24, 6)`, unique `(instrument_id, period_end, metric_name, fiscal_year, fiscal_quarter)`, `published_at`, `available_at`. `get_as_of()` enforces `available_at IS NOT NULL AND available_at <= as_of`. | `available_at` nullable in schema (silently excluded by `get_as_of()`); lacks bulk cross-instrument PIT query; lacks unit/restatement versioning. |
| `corporate_actions` | `CorporateActionModel`, `PostgresCorporateActionRepository` | `SPLIT`, `DIVIDEND`, `execution_date`, `Numeric(24, 6)` value, unique `(instrument_id, execution_date, action_type)`. | Only supports `SPLIT` and `DIVIDEND` (`CorporateActionType`); no `BONUS` alias (must map bonus shares to `SPLIT`), no rights/demergers; no ingestion path. |
| `ingestion_runs` | `IngestionRunModel`, `PostgresIngestionRunRepository` | Tracks `RUNNING`/`SUCCESS`/`FAILED` counts and errors. | Reusable for daily EOD batch monitoring. |

**Critical DB Fixture Risk:** `backend/tests/integration/conftest.py:13-22` runs `Base.metadata.create_all(engine)` and **`Base.metadata.drop_all(engine)`** directly against `settings.database_url` (`stockvue`). Verified via live inspection: after running integration tests, the local `stockvue` database contains only `alembic_version`—all tables are dropped. Running integration tests against a populated research/MVP database will destroy all ingested data unless isolated to a dedicated test database URL.

### 2.3 Domain, Services & Quantitative Pipeline
- **Security Master & Calendar (`backend/app/services/security_master.py`, `trading_calendar.py`):** Reusable for NSE instrument registration, ticker rename tracking, and trading-day calculation (handling Muhurat `half_day`/`early_close` sessions once `market_holidays` are populated).
- **Ingestion Services (`price_ingestion.py`, `fundamentals_ingestion.py`, `market_data.py`):** Idempotent upsert/deduplication and `MarketBarValidator` / `FundamentalRecordValidator` batch checks work well. Note: `PriceIngestionService` stores raw bars (unadjusted), which is the right design when paired with `AdjustedPriceService`, provided corporate actions are ingested.
- **Development Providers (`yfinance_market_data.py`, `yfinance_fundamentals.py`):**
  - `YFinanceMarketDataProvider` fetches raw OHLCV (`auto_adjust=False`) for `.NS`/`.BO`, handles 429 rate limits, and constructs `MarketBar`. Note: `get_quote()` uses `fast_info.last_price` returning float.
  - `YFinanceFundamentalsProvider` fetches **only** `ticker.get_income_stmt(freq="yearly")`, parses pandas cells with `Decimal(str(value))` (note: pandas `NaN` is not `None`, so missing income statement cells raise `DataProviderError("Invalid fundamental value...")` if converted directly or fail validation—worth fixing during hardening!), and sets neither `published_at` nor `available_at`.
- **Corporate Action & Return Domain (`adjusted_price_service.py`, `forward_return_calculator.py`, `total_return_calculator.py`):**
  - `AdjustedPriceService.adjust()` performs point-in-time split adjustment (`execution_date <= as_of_date`) in pure `Decimal`.
  - `TotalReturnCalculator` computes split- and dividend-reinvestment-adjusted forward returns using corporate actions strictly in `(observation_date, realization_date]`. This is mathematically sound and leakage-safe.
- **Feature Engine (`feature_engine.py`, `feature_calculator_registry.py`, `calculators/*.py`):**
  - 5 implemented `TECHNICAL` calculators: `ReturnCalculator` (`return`), `SMACalculator` (`sma`), `RSICalculator` (`rsi`), `ATRCalculator` (`atr`), `BollingerBandsCalculator` (`bollinger_bands`).
  - Zero `FUNDAMENTAL`, `MARKET`, `SENTIMENT`, or `MACRO` calculators.
  - **Architectural Defect Found in `DatasetBuilder` (`dataset_builder.py:366-385`):** `build_dataset()` and `build_inference_dataset()` slice `sorted_bars[: obs_idx + 1]` directly from unadjusted `bars` and pass them to `FeatureCalculationContext` **without** applying `AdjustedPriceService.adjust(..., as_of_date=obs_date)`. Thus, `ReturnCalculator`, `SMACalculator`, `RSICalculator`, `ATRCalculator`, and `BollingerBandsCalculator` produce false return jumps and distorted indicators across stock splits whenever fed raw `market_bars`.
- **Dataset & Preprocessing Pipeline (`dataset_builder.py`, `dataset_splitter.py`, `_purge.py`, `ml_dataset_adapter.py`, `standard_scaler.py`, `walk_forward_*.py`):**
  - Strong immutability, `Decimal`-to-`float64` overflow/underflow checks, `writeable=False` NumPy buffers, leakage-safe train-only `StandardScaler`, `_apply_purge_and_embargo()` (`row.observation_date < max_prior_realization_date`), and `WalkForwardSplitter` + `WalkForwardAdapter` with strict source-provenance verification.
  - **Limitation:** Entire pipeline from `FeatureMatrix` through `WalkForwardFold` and `WalkForwardResult` is **strictly single-instrument** (`instrument_id: UUID`, strict date-uniqueness assertion in `FeatureMatrix.__post_init__` lines 203–212) and uses **row-count** windows rather than **date-count** windows.

---

## 3. MVP Capability Gap Matrix

| MVP Capability | Existing Support | What Is Incomplete / Broken | What Is Missing Completely |
|---|---|---|---|
| **Nifty 50 Security Master & Historical Membership** | `companies`, `instruments`, `instrument_history`, `exchanges` tables & repos | No seed/sync for Nifty 50; no NSE sector metadata; `InstrumentHistory` tracks symbol changes only | `index_constituents` schema/repo/loader for historical inclusion/exclusion (`effective_from`, `effective_to`) |
| **Daily EOD Price Data (NSE)** | `YFinanceMarketDataProvider`, `PriceIngestionService`, `MarketBarModel`, `TradingCalendarService` | Only dev `yfinance` adapter; no batch universe scheduler/CLI; no NSE holiday seed | Production-grade NSE EOD fallback/verification provider; batch EOD ingestion orchestrator |
| **Corporate Actions (Splits, Bonuses, Dividends)** | `CorporateAction` entity/table/repo, `AdjustedPriceService`, `TotalReturnCalculator` | `DatasetBuilder` does not split-adjust bars before feature calculation | `CorporateActionsProvider` interface & adapter; `CorporateActionIngestionService`; bonus/demerger mapping |
| **Point-in-Time Fundamentals** | `FundamentalRecord` entity/table/repo with `available_at <= as_of` PIT filter | `YFinanceFundamentalsProvider` fetches yearly income stmt only, sets `available_at=None` (invisible to `get_as_of()`), no NaN guard | Quarterly filings, balance sheet/cash flow, shares outstanding, verified filing/publication timestamps, fundamental feature calculators |
| **Cross-Sectional / Multi-Instrument Dataset** | `DatasetRow`, `TargetDefinition`, `FeatureCalculationContext` | `FeatureMatrix` & `DatasetBuilder` reject multiple instruments and same-date rows; `fundamentals` context unused | `PanelFeatureMatrix`, `PanelDatasetBuilder`, stationary relative features (`close/sma - 1`, `atr/close`, cross-sectional ranks/z-scores) |
| **Multi-Instrument Walk-Forward & Baseline Eval** | `_purge.py`, `NumpySplit`, `StandardScaler`, single-instrument `WalkForwardSplitter` | Row-index windows/embargo break on multi-stock panels; no baseline models or evaluation metrics | `PanelWalkForwardSplitter` (date-indexed), Ridge/Momentum/HistMean/ZeroReturn evaluators, Cross-Sectional IC/ICIR & net-of-cost backtest |
| **News & Sentiment (IST Timestamped)** | `FeatureCategory.SENTIMENT` enum, `# NEWS_API_KEY` comment | Nothing implemented | News entities/tables, NSE/RSS ingestion with IST market-close `available_at` logic, FinBERT/scorer, sentiment API |
| **Recommendation Engine & Calibration** | `STRENGTH_*` constants in `core/constants.py`, `PredictionError` | No model registry, no `PredictionStrength` enum, no calibration checks | Prediction persistence, OOS calibration & strength gating, `BUY`/`HOLD`/`AVOID` policy, LLM grounded explainer |
| **Capital Allocation & Paper Portfolio** | `MAX_POSITION_WEIGHT = 0.20` in `constants.py` | No portfolio/order/fill entities or services | Capital sizing (integer NSE shares + India costs), paper portfolio DB tables, EOD simulated execution, benchmark tracking |
| **API & Frontend MVP** | FastAPI `/health` in `main.py` | `app/api/` and `app/application/` empty; no CORS, no schemas | REST endpoints (`/universe`, `/stocks/{symbol}`, `/recommendations`, `/allocate`, `/portfolio`), Next.js + TypeScript frontend |

---

## 4. Data Readiness Assessment (Nifty 50, Indian Equities)

### 4.1 Historical & Current Price Data
- **Repository capability:** `YFinanceMarketDataProvider` (`yfinance_market_data.py:37-90`) maps NSE symbols to `{SYMBOL}.NS` and queries `ticker.history(..., auto_adjust=False)`.
- **Realistic availability & constraints:** Yahoo Finance (`yfinance 1.7.0`) generally returns 15–25+ years of daily `.NS` OHLCV data for large active Nifty 50 companies (e.g., RELIANCE, TCS, HDFCBANK, INFY). However:
  1. It is an unofficial, rate-limited scraper (`ProviderRateLimitError` on HTTP 429) unsuitable as an unverified single source of truth for corporate-action-sensitive backtests without validation against NSE Bhavcopy.
  2. Delisted, merged, or suspended historical Nifty 50 members (e.g., `HDFC.NS` merged in July 2023, `YESBANK.NS` dropped in 2020, `ZEEL.NS`, `INFRATEL.NS` -> `INDUSINDBK`/`BHARTIARTL` changes, `CAIRN.NS`, `SATYAMCOMP.NS`) frequently have truncated, discontinued, or missing series in Yahoo Finance.
  3. **Actionable improvement (without schema change):** For official NSE EOD truth, NSE publishes daily Equity **Bhavcopy** archives (official OHLCV + total traded quantity + ISIN). Supporting a CSV/Bhavcopy backfill or secondary verification adapter alongside `yfinance` eliminates Yahoo tick/split glitches for historical NSE equity bars.

### 4.2 Historical & Current Fundamentals
- **Repository capability vs reality:**
  - Database schema (`fundamental_records`) and `PostgresFundamentalRecordRepository.get_as_of()` are **properly designed for PIT research**: records without `available_at` are strictly excluded (`available_at IS NOT NULL AND available_at <= as_of`).
  - However, **`YFinanceFundamentalsProvider` is not viable for historical fundamental modeling**:
    1. It calls only `ticker.get_income_stmt(freq="yearly")` (`yfinance_fundamentals.py:40-42`)—missing balance sheet (book value, debt, equity), cash flow (OCF, FCF, capex), quarterly statements (Indian listed companies report quarterly under SEBI LODR), and historical shares outstanding.
    2. Yahoo Finance typically exposes only **4–5 recent annual periods** (and 4–5 recent quarters), which is far too short for multi-year walk-forward validation across market regimes (2015–2025).
    3. It sets `published_at=None` and `available_at=None`, meaning **0 records** returned by `YFinanceFundamentalsProvider` can ever be read by `get_as_of()`.
    4. Yahoo Finance does not provide exact filing/board-meeting release timestamps (`available_at`), and financial items may reflect **restated** rather than originally-filed as-reported figures.
- **Realistic Indian fundamental sources:**
  - **NSE/BSE XBRL / Corporate Filings (Primary free PIT truth):** Under SEBI LODR Reg. 33, Indian companies file quarterly/annual financial results with exact exchange dissemination timestamps on NSE/BSE (`published_at`). Scraping/ingesting NSE/BSE filing announcements + XBRL/structured results gives genuine PIT timestamps (`available_at`).
  - **Commercial/Curated PIT Indian Fundamentals (e.g., Screener.in export/API if licensed, CMOTS, Accord Fintech, Capitaline, Refinitiv/FactSet, EODHD/FMP):** Free `yfinance` / Screener web views generally lack historical restatement tracking and exact filing timestamps. For **MVP Phase 1 (current live fundamental snapshot + conservative PIT lag)**, Yahoo `balance_sheet` + `cashflow` + `quarterly_income_stmt` can populate *current* stock detail cards (explicitly displaying `period_end`), while historical fundamental ML backtesting must **either** use exchange filing timestamps (`available_at`) **or** enforce a strict conservative filing-lag rule (e.g., `period_end + 60 days` for Q4/annual, `period_end + 45 days` for Q1–Q3, clearly tagged as lagged-proxy rather than true exchange timestamp) and **never** use `available_at = period_end`.

### 4.3 Corporate Actions
- **Repository capability:** `corporate_actions` table + `AdjustedPriceService` + `TotalReturnCalculator` exist and are unit/integration tested with synthetic/manual fixtures.
- **Gap:** Zero corporate action ingestion exists. Additionally, Indian equities frequently execute:
  - **Bonus issues** (e.g., 1:1, 1:2, 2:1 bonus = economically identical to a stock split of ratio `(existing + bonus) / existing`, e.g., `1:1 bonus` $\rightarrow$ `SPLIT` ratio `Decimal("2")`).
  - **Demergers / Spin-offs** (e.g., Reliance $\rightarrow$ Jio Financial in 2023; ITC $\rightarrow$ ITC Hotels in 2025; Tata Motors CV/PV demerger). Without handling demerger adjustment factors, raw price drops on demerger ex-dates appear as massive false negative returns (`-10%` to `-40%`) in both features and `TotalReturnCalculator` targets!
  - **Dividends** (regular, interim, and special dividends): `TotalReturnCalculator` handles cash dividends cleanly via reinvestment on raw ex-date close, provided ex-date cash dividend amounts (`DIVIDEND`) are ingested.

### 4.4 Historical Index Membership & Survivorship-Bias Risks
- **Current state:** Zero representation of index membership in DB (`alembic/versions/`). `InstrumentHistory` (`instrument_history.py`) tracks symbol/exchange changes only.
- **Why survivorship bias is severe for Nifty 50:**
  - Nifty 50 undergoes semi-annual reviews (March and September) plus event-driven replacements. Between 2015 and 2026, roughly 20–25+ constituent changes occurred (including major collapses/exits like `YESBANK`, `IBULHSGFIN`, `ZEEL`, `VEDL`, `GAIL`, `IOC`, `SHREECEM`, `UPL`, and the `HDFC` merger).
  - Running a 10-year cross-sectional backtest on *current* 2026 Nifty 50 constituents leaks future index inclusion (winners that rallied into Nifty 50) and omits losers that were ejected after severe drawdowns—artificially inflating historical returns, Sharpe, and IC.
- **Mitigation:**
  1. Add an `index_constituents` table (`index_code`, `instrument_id`, `effective_from`, `effective_to`, `source`).
  2. Seed Nifty 50 historical additions/deletions from official NSE index reconstitution circulars/archives (2015–present minimum, ideally 2010–present).
  3. Require `DatasetBuilder` (panel mode) to filter `(observation_date, instrument_id)` against `effective_from <= observation_date <= effective_to`. Any evaluation run where historical constituents are incomplete must emit an explicit `is_survivorship_bias_free = False` warning flag and **block** statistical validation claims.

---

## 5. Multi-Instrument Architecture Proposal

### 5.1 Why Existing Single-Instrument Contracts Should Not Be Mutated
`FeatureMatrix.__post_init__` (`backend/app/domain/prediction/dataset.py:193-212`) enforces single-`instrument_id` ownership and strictly increasing unique `observation_date`s. `WalkForwardFold` and `WalkForwardResult` bind to `source_matrix_instrument_id: UUID` and integer row-index window slices (`walk_forward_fold.py`, `walk_forward_splitter.py`). Mutating these contracts would break 794 passing tests and weaken single-instrument invariants.

### 5.2 Proposed Domain & Service Contracts (Additive Layer)
Notice that **`DatasetRow` and `InferenceRow` already carry `instrument_id: UUID` and `observation_date: date`!** We can reuse them directly inside panel-level containers:

1. **Universe & Index Membership (Domain + DB):**
   - `IndexConstituent(index_code: str, instrument_id: UUID, effective_from: date, effective_to: date | None)`
   - `IndexConstituentRepository.get_constituents_as_of(index_code: str, as_of: date) -> list[UUID]` and `get_membership_windows(index_code: str, start: date, end: date)`.

2. **Price-Adjusted & PIT Context Fix in `DatasetBuilder` / `PanelDatasetBuilder`:**
   - Before computing technical features on `obs_date` for an instrument, adjust historical bars `<= obs_date` using `AdjustedPriceService.adjust(history_bars, actions, as_of_date=obs_date)`.
   - To avoid $O(T^2)$ Python Decimal recomputation across 50 stocks × 2,500 days (~125,000 rows), compute split-adjusted bar segments *per split regime* (between consecutive split `execution_date`s $s_k$ and $s_{k+1}$, the point-in-time adjusted price history is identical for all `obs_date` in $[s_k, s_{k+1})$) and populate `FeatureCalculationContext.fundamentals` via `FundamentalRecordRepository.get_as_of(instrument_id, as_of=nse_close_utc)`.
   - **Feature Stationarity Rule:** Raw `SMACalculator` and `ATRCalculator` output INR price units (e.g., MRF ₹1,30,000 vs ITC ₹450), which are non-comparable cross-sectionally and non-stationary over time. Add scale-invariant technical feature calculators (or derived normalized features) such as:
     - `price_to_sma_ratio`: `close / sma(w) - 1`
     - `atr_pct`: `atr(w) / close`
     - `bb_percent_b`: `(close - lower) / (upper - lower)` and `bb_bandwidth`: `(upper - lower) / middle`
     - Multi-horizon trailing returns (`return(w)` for $w \in \{5, 20, 60, 120, 252\}$)
     - `volatility(w)`: realized rolling return standard deviation
     - `volume_ratio(w)`: `volume / sma_volume(w)`

3. **Panel Dataset Contracts (`backend/app/domain/prediction/panel_dataset.py`):**
   - `PanelFeatureMatrix`:
     - `universe_code: str` (e.g., `"NIFTY50"`)
     - `instrument_ids: tuple[UUID, ...]`
     - `feature_names: tuple[str, ...]`
     - `feature_definitions: tuple[FeatureDefinition, ...]`
     - `target_definition: TargetDefinition`
     - `rows: tuple[DatasetRow, ...]` — **Canonical Ordering Invariant:** strictly sorted by `(observation_date, instrument_id)` with zero duplicate `(observation_date, instrument_id)` pairs.
     - `observation_dates: tuple[date, ...]` (sorted unique trading dates)
     - `is_survivorship_bias_free: bool` (explicit provenance audit flag!)
   - `PanelInferenceMatrix`: unlabeled counterpart built from `InferenceRow`s for the latest `observation_date` (or date window) across all active Nifty 50 constituents.

4. **Panel Dataset Construction Flow (`PanelDatasetBuilder`):**
   ```text
   TradingCalendarService.get_trading_days("NSE", start, end)
     └── for each date t:
           constituents_t = IndexConstituentRepo.get_constituents_as_of("NIFTY50", t)
           for each inst_id in constituents_t:
             - bars <= t (split-adjusted as_of_date = t via AdjustedPriceService)
             - fundamentals <= close(t) (via FundamentalRecordRepo.get_as_of)
             - compute FeatureValues -> drop if incomplete
             - compute TotalReturn target over (t, t+h] -> drop if unrealizable
             - emit DatasetRow(inst_id, obs_date=t, realization_date=r_date, features, target)
   ```

---

## 6. Predictive Validation Proposal

### 6.1 Multi-Instrument Chronological Walk-Forward Validation
Single-instrument `WalkForwardSplitter` (`walk_forward_splitter.py:110-131`) slices `rows[train_start:train_end]` by raw integer row counts. On a 50-stock panel, row-index slicing would tear a single trading day across train and validation boundaries and miscount `embargo_bars` as individual stock-rows rather than trading days.

**Proposed `PanelWalkForwardSplitter` Mechanics:**
1. **Group by Trading Date:** Group `PanelFeatureMatrix.rows` by unique sorted trading dates $D = [d_0, d_1, \dots, d_{T-1}]$.
2. **Date-Count Windows:** `train_window_days` ($W_{tr}$), `val_window_days` ($W_v$), `test_window_days` ($W_{te}$), and `step_days` ($S$) count **distinct trading dates**, not rows:
   - Expanding fold $k$: train dates $D[0 : W_{tr} + k S]$, val dates $D[W_{tr} + k S : W_{tr} + k S + W_v]$, test dates $D[\dots + W_{te}]$.
   - Rolling fold $k$: train dates $D[k S : k S + W_{tr}]$, val/test immediately following.
3. **Panel Purge & Date-Level Embargo:**
   - Compute `max_train_realization = max(r.realization_date for r in train_rows)` across **all** instruments in fold $k$'s training dates.
   - **Validation Purge:** Exclude every validation *row* (or entire validation date $d$, preserving cross-sectional balance when any constituent has `d < max_train_realization`) where `row.observation_date < max_train_realization`. Reusing `_apply_purge_and_embargo()`'s strict `<` inequality on `observation_date < max_prior_realization_date` preserves exact half-open `(obs, real]` semantics, **except embargo must advance by `embargo_days` distinct trading dates**, not `embargo_bars` individual stock rows!
   - **Test Purge & Embargo:** Compute `max_prior_realization = max(train + retained val realization_dates)` and purge/embargo test dates identically.
4. **Leakage-Safe Fold Preprocessing:**
   - Option A (Pooled Training Scaling): Fit `StandardScaler` on `(N_train_rows, D)` from `train_rows` only, then transform `val_rows` and `test_rows`—safe **only** for stationary relative features (`return`, `close/sma - 1`, `rsi`, `atr/close`).
   - Option B (Cross-Sectional Standardization, Preferred for Cross-Sectional Alpha): On each trading date $t$ independently, cross-sectionally standardize (z-score or rank-to-$[-1, 1]$ / Gaussian rank) each feature across the $\le 50$ Nifty 50 stocks present on date $t$. Because standardization occurs strictly within a single date $t$, it has **zero temporal look-ahead leakage** and prevents macro volatility regime shifts from distorting feature scales. If pooled scaling is additionally applied for target or Ridge regression intercept stability, it must be fitted on `train_rows` only.

### 6.2 Fair Evaluation Framework: Baselines vs Ridge Regression
All four models must be evaluated on the **exact same `PanelWalkForwardResult` folds**, with target $y_{i,t} = R_{i,t \to t+h}^{\text{total}}$ (recommended horizons: $h=5$ trading days and $h=20$ trading days), after applying realistic Indian equity transaction costs (delivery round-trip estimate: STT 0.10% each side on delivery = 20 bps + stamp duty/exchange/SEBI/GST + slippage $\approx 25$–$35$ bps round-trip; report both gross and net-of-cost!).

#### Contender Models
1. **Zero Return (`ZeroReturnModel`):** $\hat{y}_{i,t} = 0$. Null benchmark for MSE/RMSE/MAE and directional accuracy.
2. **Historical Mean (`HistoricalMeanModel`):**
   - Variant A (Pooled): $\hat{y}_{i,t} = \bar{y}_{\text{train}}$ (mean forward return across fold training window). Tests whether drift alone explains forecast error.
   - Variant B (Per-Instrument): $\hat{y}_{i,t} = \bar{y}_{i,\text{train}}$ (shrunk/falling back to pooled mean for new Nifty entrants).
3. **Momentum (`MomentumBaselineModel`):** Univariate cross-sectional rank/linear mapping of trailing total return (e.g., 20-day and 60-day or 12-1 month return if 252d history loaded), where slope/sign is fitted strictly on `train_rows` (or fixed rule + validation horizon choice). Represents the canonical non-ML quantitative factor benchmark.
4. **Ridge Regression (`RidgeModel`):** Linear L2-regularized regression $\min_w \|X_{\text{train}} w - y_{\text{train}}\|_2^2 + \alpha \|w\|_2^2$ (closed-form solved in NumPy via `(X^T X + alpha I)^-1 X^T y` or SVD—no `scikit-learn` dependency required if deferred, or via `scikit-learn` once explicitly approved). Hyperparameter $\alpha \in \{1, 10, 100, 500, 1000, 5000\}$ selected **per fold strictly on `val_rows`** (maximizing mean validation cross-sectional Rank IC or minimizing validation MSE), never tuned on `test_rows`.

#### Evaluation Metrics (Never Confuse Time-Series Correlation with Cross-Sectional IC!)
- **Primary Ranking Metric — Cross-Sectional Information Coefficient (IC):**
  - On each non-overlapping test date $t$ (or daily with Hansen-Hodrick / Newey-West lag-$h$ adjusted standard errors when $S < h$):
    $$\text{RankIC}_t = \text{SpearmanCorr}_{i \in U_t}(\hat{y}_{i,t}, y_{i,t}), \qquad \text{PearsonIC}_t = \text{PearsonCorr}_{i \in U_t}(\hat{y}_{i,t}, y_{i,t})$$
  - Note: Zero Return and Pooled Historical Mean have undefined/zero cross-sectional variance and therefore $\text{IC}_t \equiv 0$; Momentum and Ridge compete directly on $\overline{\text{RankIC}}$, $\text{ICIR} = \overline{\text{RankIC}} / \sigma_{\text{RankIC}}$, % positive IC dates, and Newey-West $t$-statistic.
  - Why this distinction matters: Single-instrument time-series correlation ($\text{Corr}_t(\hat{y}_{i,t}, y_{i,t})$) conflates broad Nifty 50 market beta and regime drift with stock-selection skill, and breaks whenever a stock enters/exits the index.
- **Portfolio Simulation Metrics (Long-Only & Long-Short):**
  - **Top-Quintile vs Bottom-Quintile Spread:** Equal-weight Top 10 stocks vs Bottom 10 stocks ranked on $\hat{y}_{i,t}$ on each rebalance date (net of transaction costs).
  - **Long-Only Top-10 vs Nifty 50 Equal-Weight Benchmark:** Practical metric for Indian retail decision support (since retail cash-equity users rarely short single stocks): excess CAGR, Sharpe ratio, Sortino, max drawdown, annual turnover.
- **Forecast & Calibration Metrics:**
  - Out-of-sample $R^2_{\text{OOS}}$ against Zero Return and Historical Mean.
  - Calibration regression on out-of-sample predictions ($y_{i,t} = \beta_0 + \beta_1 \hat{y}_{i,t}$): check $\beta_1 > 0$ and quantile monotonicity ($E[y \mid Q_5] > E[y \mid Q_4] > \dots > E[y \mid Q_1]$).
- **Acceptance Gate:** Ridge Regression must strictly outperform **all three baselines** on out-of-sample net-of-cost Top-10 excess return / Rank ICIR with $t$-stat $\ge 2.0$ across out-of-sample folds before any "predicted return" or "strong prediction" UI badge is enabled. Do **not** introduce tree ensembles, XGBoost, LightGBM, or neural nets unless linear Ridge establishes clean baseline behavior and validation diagnostics show specific non-linear interaction structure worth testing.

---

## 7. Sentiment Strategy (Indian Equities / Nifty 50)

### 7.1 Current State vs Data Reality
Only `FeatureCategory.SENTIMENT` (`feature_category.py:8`) and a commented `# NEWS_API_KEY` in `.env.example` exist. No news entities, schemas, providers, or NLP libraries exist.

### 7.2 Realistic Timestamped Sources for Nifty 50
1. **Primary Structured Source — NSE / BSE Corporate Announcements (High Signal, Exact Timestamp):**
   - Official NSE Corporate Announcements feed/archive provides exact dissemination timestamps (IST), symbol/ISIN linkage, and categories (Financial Results, Board Meetings, Order Wins, Credit Ratings, Acquisitions, Regulatory Notices).
   - High signal-to-noise ratio, unambiguous ticker mapping, no clickbait duplication.
2. **Secondary News Sources — Indian Financial RSS Feeds (Live / Forward Collection):**
   - Economic Times Markets, Mint, Business Standard, Moneycontrol RSS feeds provide `pubDate` timestamps for daily forward ingestion.
   - **Limitation:** RSS feeds only expose recent headlines (hours/days) and lack free multi-year historical archives.
3. **Historical Research Prototype Only — GDELT v2:**
   - Free timestamped global news index back to 2015, usable only for coarse exploratory event studies—noisy Indian company entity resolution and generic tone scores make it unsuitable as a production feature without heavy cleaning.
4. **Paid APIs (Future Upgrade Only):** Marketaux, Finnhub, EODHD News, or LSEG/Refinitiv if budget permits, noting free tiers generally lack deep Indian historical coverage.

### 7.3 Strict Point-in-Time Alignment & Phased Sentiment Architecture
- **IST Market-Close Cutoff Rule:** NSE equity trading closes at **15:30 IST**. For an end-of-day decision run generated at `T` (e.g., 16:00 IST or pre-market next day):
  - An article/announcement with `published_at <= T_cutoff` gets `available_at = max(published_at, ingested_at)`.
  - News published *after* 15:30 IST on trading day $t$ **cannot** be joined to day-$t$'s close bar (`observation_date = t`); it must roll to `t+1`.
- **Two-Stage Strategy (Honest & Leakage-Free):**
  1. **MVP Phase (Display + Forward Archive + Event Flagging):** Begin ingesting NSE corporate announcements + RSS headlines into a `news_items` table (`article_id`, `instrument_id`, `source`, `headline`, `url`, `published_at`, `available_at`, `raw_sentiment_score`, `model_version`) from Day 1 of MVP launch. Compute headline sentiment deterministically (e.g., local FinBERT / lexicon scorer—never ad-hoc prompt scores treated as ML history) and expose it in the Stock Detail UI as **context and event risk alerts** (e.g., recent earnings/regulatory filing), NOT in historical ML backtests!
  2. **Post-Accumulation Research Gate:** Only incorporate `sentiment` features into predictive models once $\ge 12$–$24$ months of clean PIT-timestamped Nifty 50 news/announcement archives exist and demonstrate positive marginal out-of-sample Rank IC on top of Price + Fundamental factors.

---

## 8. Recommendation Engine Design

### 8.1 Core Separation of Concerns
Per `README.md` and `docs/architecture.md`:
> **LLMs explain quantitative outputs — they do not generate numerical signals.**

All recommendation ratings (`BUY` / `HOLD` / `AVOID`), prediction strength tiers, uncertainty intervals, and capital weights must be computed deterministically in Python domain/application services and persisted with full version provenance (`dataset_hash`, `model_version`, `feature_version`, `as_of_date`) before any optional LLM narration runs.

### 8.2 Deterministic Decision Pipeline
For each Nifty 50 constituent $i$ on EOD date $t$:
1. **Data Quality Gate:** Check bar freshness (`TradingCalendarService`), corporate action completeness, and PIT fundamental availability. If `market_bars` are stale/missing (`DATA_STALE` / `UNAVAILABLE`), suppress `BUY` and force rating to `HOLD` (if held) or `AVOID` / `UNAVAILABLE` with strength `LIMITED`.
2. **Quantitative Score & Prediction Layer:**
   - **If a validated ML/factor model passed the Section 6.2 Gate:** Compute cross-sectional expected excess return $\hat{r}_{i,t}$ and cross-sectional percentile rank $p_{i,t} \in [0, 1]$ plus empirical out-of-sample prediction interval $[\hat{r}_{i,t} - z \cdot \hat{\sigma}_{\text{OOS}}, \hat{r}_{i,t} + z \cdot \hat{\sigma}_{\text{OOS}}]$ derived from validation/OOS residuals.
   - **Until an ML model passes the validation gate:** Do **not** fabricate ML return predictions or arbitrary weighted factor scores (`0.4*tech + 0.4*fund + 0.2*sent` is explicitly prohibited). Instead, output a transparent **Rule-Based Quantitative Screen** (e.g., cross-sectional Momentum rank, Volatility regime, RSI extreme check, Valuation/ROE rank) with `prediction_strength = LIMITED` and clear UI labeling that predictive return estimation is uncalibrated/disabled.
3. **Empirically Grounded `PredictionStrength` Calibration:**
   Reuse `STRENGTH_*` constants (`VERY_STRONG`, `STRONG`, `MODERATE`, `DEVELOPING`, `LIMITED` in `core/constants.py:40-44`) mapped strictly from out-of-sample validation evidence—never arbitrary thresholds:
   - `LIMITED`: Model OOS Rank IC $t$-stat $< 2.0$, calibration slope $\beta_1 \le 0$, or insufficient history/missing PIT data. (Prediction badge suppressed/muted; uncertainty highlighted.)
   - `DEVELOPING`: OOS Rank IC $t$-stat $\ge 2.0$ across $\ge 12$ test months, positive quantile monotonicity, moderate drawdown.
   - `MODERATE` / `STRONG` / `VERY_STRONG`: Strictly gated by progressively tighter OOS ICIR, net-of-cost Top-Bottom spread $t$-stat, empirical calibration stability across rolling windows, and agreement across factor regimes (exact threshold schedule locked in validation spec once first benchmark results are observed).
4. **Action Mapping (`BUY` / `HOLD` / `AVOID`):**
   - **New / Prospective Positions:**
     - `BUY`: Passes data quality + risk guardrails (e.g., realized vol below extreme cap), ranks in top cross-sectional quantile (e.g., top 20% = top 10 Nifty 50 stocks) **and** expected net-of-cost excess return $> 0$ (when calibrated).
     - `AVOID`: Bottom cross-sectional quantile, negative expected net return, severe volatility/drawdown breach, or disqualifying event/quality flag.
     - `HOLD`: Middle neutral zone (neither top-conviction buy nor bottom avoid).
   - **Existing Paper Portfolio Holdings:** Apply hysteresis/turnover buffer (e.g., stay `HOLD` unless rank drops below median/bottom tercile or risk stop triggers) so small daily rank jitter doesn't churn users in unnecessary STT/brokerage costs.
5. **LLM Explanation Layer (`IExplainer`):**
   - Receives a strict structured JSON payload (`symbol`, `rating`, `prediction_strength`, exact `feature_values`, top linear Ridge feature contributions $w_j \cdot x_{i,j}$ or rule flags, latest fundamental metrics with `period_end`/`available_at`, and top recent `news_items` headlines).
   - Generates a 3–5 sentence plain-English rationale referencing **only** the supplied numbers, validated via output assertions / fallback template if an LLM API is unconfigured or unavailable.

---

## 9. Portfolio Architecture (Capital Allocation & Paper Portfolio)

### 9.1 Capital-Based Investment Suggestions (`CapitalAllocationService`)
Given user inputs: `capital_inr: Decimal` (e.g., ₹1,00,000), `risk_profile` (`CONSERVATIVE` / `MODERATE` / `AGGRESSIVE`), and constraints (defaulting to `MAX_POSITION_WEIGHT = 0.20` from `backend/app/core/constants.py:52`, or tighter `0.10`–`0.15` for 10+ stock diversification):
1. **Candidate Selection:** Filter Nifty 50 universe to `BUY` candidates (or Top-$K$ ranked valid stocks, $K \in [5, 15]$ scaled by capital size so integer share prices don't break small portfolios—e.g. a ₹50,000 portfolio cannot hold 15 stocks if one stock like Page/Shree/MRF trades at ₹15,000–₹40,000/share).
2. **Risk-Aware Weighting:** Compute inverse-volatility weights $w_i \propto \text{score}_i^+ / \sigma_{i,60d}$ (or equal-risk-contribution) capped at `max_position_weight`, reserving a user-configurable cash buffer (e.g., 5%–10% for Conservative).
3. **Integer Share & Indian Cost Discretization:**
   - NSE cash equities trade in integer quantities (`qty = floor((w_i * investable_cash) / reference_price)`).
   - Estimate Indian delivery charges transparently (STT 0.1% on buy/sell, NSE transaction charge ~0.00325%, SEBI fee, stamp duty 0.015% on buy, 18% GST on brokerage/exchange fees).
   - Report `allocated_amount`, `estimated_charges`, `unallocated_cash`, and `effective_weights`.

### 9.2 Paper Portfolio Architecture
Add domain entities and PostgreSQL tables:
- `paper_portfolios`: `portfolio_id`, `name`, `initial_capital` (`Numeric(18, 2)`), `cash_balance` (`Numeric(18, 2)`), `currency` (`"INR"`), `created_at`.
- `paper_holdings`: `holding_id`, `portfolio_id`, `instrument_id`, `quantity` (`Numeric(18, 6)` or integer), `avg_cost_basis` (`Numeric(18, 6)`), unique `(portfolio_id, instrument_id)`.
- `paper_orders`: `order_id`, `portfolio_id`, `instrument_id`, `side` (`BUY`/`SELL`), `quantity`, `status` (`PENDING`/`FILLED`/`CANCELLED`/`REJECTED`), `signal_date`, `recommendation_id` (audit link), `created_at`.
- `paper_fills`: `fill_id`, `order_id`, `execution_date`, `fill_price`, `gross_amount`, `fees_and_taxes`, `net_amount`, `created_at`.
- `paper_portfolio_snapshots`: `snapshot_id`, `portfolio_id`, `snapshot_date`, `equity_value`, `cash_balance`, `total_nav`, `benchmark_nav` (Nifty 50), `daily_return`, `max_drawdown`.

**Leakage-Free Execution Convention:**
- Signals generated from day-$t$ EOD close create `PENDING` orders executed at day-$(t+1)$ **open price** (from `MarketBar.open` on the next NSE trading day via `TradingCalendarService`), deducting cash + simulated delivery fees. Never fill at day-$t$ close after seeing day-$t$ close!
- Corporate action processor applies `SPLIT` adjustments (scaling holding `quantity *= factor` and `avg_cost_basis /= factor`) and `DIVIDEND` credits (`cash_balance += quantity * dividend_per_share`) on `execution_date`.

---

## 10. Frontend Integration Plan

### 10.1 Current Frontend Readiness
**0% implemented.** No `frontend/` folder, `package.json`, TypeScript config, or Next.js skeleton exists in `d:\StockVue`. Backend API (`backend/app/main.py`) exposes only `GET /health` with no domain endpoints or CORS middleware.

### 10.2 Minimum End-to-End API & User Journey (Next.js + TypeScript + Tailwind)
Keep the MVP frontend focused on **4 core screens** backed by **6–7 FastAPI v1 endpoints** under `/api/v1`:

| User Journey Step | Frontend Route | Required Backend API Endpoints | Core Data Displayed |
|---|---|---|---|
| **1. Daily Nifty 50 Overview** | `/` | `GET /api/v1/universe/nifty50/overview` | Last NSE EOD date, data freshness badge, Nifty 50 table filterable by `BUY`/`HOLD`/`AVOID`, sector, and strength (`LIMITED`/`DEVELOPING`/etc.) |
| **2. Stock Deep-Dive & Explanation** | `/stocks/[symbol]` | `GET /api/v1/stocks/{symbol}/analysis`<br>`GET /api/v1/stocks/{symbol}/history` | Split-adjusted OHLC chart, Return/SMA/RSI/ATR/BB indicators, fundamentals (`period_end` + `available_at` shown), IST-timestamped news & sentiment tag, deterministic signal breakdown + grounded LLM summary |
| **3. Capital Allocation Planner** | `/allocate` | `POST /api/v1/portfolio/suggest-allocation` | Input ₹ capital, risk profile, max stock weight $\rightarrow$ integer share breakdown, estimated Indian taxes/fees, cash remainder, one-click "Apply to Paper Portfolio" |
| **4. Paper Portfolio Tracker** | `/portfolio` | `GET /api/v1/portfolios/{id}`<br>`POST /api/v1/portfolios`<br>`POST /api/v1/portfolios/{id}/orders` | Total NAV, cash, holdings with unrealized P&L, order/fill history, NAV vs Nifty 50 chart, simulated EOD execution status |

---

## 11. Risks & Dependencies

| Risk / Dependency | Severity | Impact & Evidence in Repo | Mitigation |
|---|---|---|---|
| **Integration test teardown drops all tables on `stockvue` DB** | **Critical** | `backend/tests/integration/conftest.py:13-22` runs `Base.metadata.drop_all(engine)` against `settings.database_url`. Verified: DB currently has only `alembic_version`. | Introduce separate `TEST_DATABASE_URL` (e.g., `stockvue_test`) before seeding any persistent Nifty 50 data. |
| **No corporate action ingestion + unadjusted features in `DatasetBuilder`** | **Critical** | `dataset_builder.py:366-385` passes raw unadjusted bars to `ReturnCalculator`/`SMACalculator`/`RSICalculator`; zero `CorporateAction` provider exists. Stock splits & demergers corrupt technical features. | Add `CorporateActionsProvider` + `CorporateActionIngestionService`; apply `AdjustedPriceService.adjust(..., as_of_date=obs_date)` inside dataset builders. |
| **Survivorship bias in historical Nifty 50 backtests** | **High** | No `index_constituents` table; `yfinance` lacks delisted/merged Indian equities (`HDFC`, `YESBANK` history issues). | Build `index_constituents` table + seed official NSE constituent history; tag incomplete runs `is_survivorship_bias_free=False`. |
| **Zero PIT timestamps in `YFinanceFundamentalsProvider`** | **High** | `yfinance_fundamentals.py:72-79` leaves `available_at=None`; `PostgresFundamentalRecordRepository.get_as_of()` excludes all `available_at IS NULL` rows. | Add NSE/BSE filing timestamp ingestion or separate PIT-lagged research policy; add quarterly/balance-sheet/cashflow extraction + NaN checks. |
| **Look-ahead / turnover Illusion from daily overlapping horizons** | **Medium** | `WalkForwardSplitter` permits `step_size < test_window_size` (`walk_forward_config.py:42-46`). Overlapping horizons inflate naive $t$-stats. | Use non-overlapping test evaluation (`step_days >= horizon_bars`) or Newey-West HAC standard errors + realistic Indian delivery fees. |
| **External API / Dependency Constraints** | **Medium** | `yfinance` rate-limiting (`429`), schema changes in Yahoo Finance; `pyproject.toml` lacks `scikit-learn` (needed only if chosen over NumPy Ridge closed-form, which needs zero new deps) and news/NLP packages (`feedparser`, `transformers`). | Keep `yfinance` wrapped behind `MarketDataProvider`/`FundamentalsProvider` protocols; implement Ridge + Spearman IC in pure NumPy/SciPy (or add `scipy`/`scikit-learn` deliberately when needed). |

---

## 12. Recommended Implementation Sequence (Milestones M1–M6)

Keep milestones minimal, testable, and aligned to real dependencies (avoiding speculative phases):

- **Milestone M1 — Nifty 50 Data Foundation, PIT Hygiene & Corporate Actions:**
  - Isolate integration test DB (`TEST_DATABASE_URL` in `tests/integration/conftest.py`) and clean up 0-byte tracked files / stale `README.md`.
  - Fix `DatasetBuilder` (`build_dataset` & `build_inference_dataset`) to call `AdjustedPriceService.adjust(..., as_of_date=obs_date)` prior to feature calculation.
  - Add `index_constituents` table/model/repo + Nifty 50 historical membership seed + NSE holiday seed (`market_holidays`).
  - Add `CorporateActionsProvider` + `CorporateActionIngestionService` (splits/bonuses/dividends), upgrade `YFinanceFundamentalsProvider` (NaN handling, balance sheet/cashflow/quarterly, explicit `available_at` policy or NSE announcement PIT source), and build a batch Nifty 50 EOD ingestion CLI/orchestrator (`backend/scripts/`).
- **Milestone M2 — Multi-Instrument Panel Dataset, Stationary Features & Panel Walk-Forward:**
  - Add scale-invariant technical calculators (`close/sma - 1`, `atr/close`, `bb_percent_b`, `volatility`, `volume_ratio`) + initial PIT fundamental ratio calculators (`pe`/`earnings_yield` or `roe`/`debt_to_equity` once verified PIT records exist).
  - Implement `PanelFeatureMatrix`, `PanelInferenceMatrix`, `PanelDatasetBuilder`, and `PanelWalkForwardSplitter` (date-indexed windows, cross-panel purge, trading-day embargo).
- **Milestone M3 — Baseline & Ridge Evaluation Harness (Go/No-Go Predictive Gate):**
  - Implement `ZeroReturn`, `HistoricalMean`, `Momentum`, and `RidgeRegression` (train-only scaling/cross-sectional z-scoring, validation-tuned $\alpha$) inside `PanelWalkForwardSplitter`.
  - Implement Cross-Sectional Rank IC / ICIR / Newey-West $t$-stat / Top-Bottom quintile net-of-cost backtester. Produce a reproducible empirical benchmark report on Nifty 50 before enabling any calibrated prediction badges.
- **Milestone M4 — Recommendation Engine, Capital Allocation & Paper Portfolio:**
  - Implement `PredictionStrength` calibration gate, `BUY`/`HOLD`/`AVOID` policy, `CapitalAllocationService` (INR integer shares + Indian fee model), Paper Portfolio domain/ORM/migrations/services (next-open simulated fills + corporate-action adjustments), and deterministic grounded `ExplainerService` (optional LLM narration).
- **Milestone M5 — Timestamped News & Live Sentiment Ingestion:**
  - Add `news_items` schema/repository, NSE Corporate Announcements + Indian RSS adapters with strict 15:30 IST cutoff `available_at`, and sentiment scoring exposed for UI context + forward PIT archive accumulation.
- **Milestone M6 — FastAPI v1 Routes & Next.js MVP Frontend:**
  - Build `app/application/` use-cases, `app/api/` v1 routers + Pydantic schemas + CORS, and the 4-screen Next.js + TypeScript MVP frontend (`/`, `/stocks/[symbol]`, `/allocate`, `/portfolio`).

---

## 13. Exact Files Likely to Change in the Next Milestone (**M1**)

### Existing Files Likely to Modify
- `backend/tests/integration/conftest.py` — Isolate integration tests away from the primary `stockvue` development database (protect ingested Nifty 50 data from `drop_all()`).
- `backend/app/core/config.py` and `.env.example` — Add optional `test_database_url` setting.
- `backend/app/services/prediction/dataset_builder.py` — Apply `AdjustedPriceService.adjust(..., as_of_date=obs_date)` before `FeatureCalculationContext` construction in `build_dataset()` and `build_inference_dataset()`.
- `backend/app/infrastructure/providers/development/yfinance_fundamentals.py` — Guard `NaN` values, support quarterly/balance-sheet/cash-flow metrics, and address missing `published_at`/`available_at`.
- `backend/app/infrastructure/database/registry.py` — Register the new `IndexConstituentModel`.
- `backend/app/domain/providers/__init__.py` & `backend/app/services/__init__.py` — Export corporate-action provider/service.
- `README.md` — Update implementation status to reflect Phases 4–5.5.3 accurately.

### New Files Likely to Create in M1
- `backend/app/domain/entities/index_constituent.py` — `IndexConstituent` domain entity (`index_code`, `instrument_id`, `effective_from`, `effective_to`).
- `backend/app/domain/repositories/index_constituent_repository.py` — Repository ABC (`get_constituents_as_of`, etc.).
- `backend/app/infrastructure/database/models/index_constituent.py` — SQLAlchemy `IndexConstituentModel`.
- `backend/app/infrastructure/database/repositories/index_constituent.py` — PostgreSQL implementation.
- `backend/alembic/versions/<rev>_add_index_constituents.py` — Alembic migration for `index_constituents` (plus indexes on `market_bars`/`fundamental_records` for panel reads if needed).
- `backend/app/domain/providers/corporate_actions.py` — `CorporateActionsProvider` protocol.
- `backend/app/infrastructure/providers/development/yfinance_corporate_actions.py` — Dev adapter for `.splits`/`.dividends`.
- `backend/app/services/corporate_action_ingestion.py` — Idempotent `CorporateActionIngestionService` with `IngestionRun` auditing.
- `backend/scripts/seed_nse_universe.py` & `backend/scripts/ingest_nifty50_eod.py` — Reproducible scripts to seed NSE exchange, holidays, Nifty 50 instruments + constituent history, and ingest EOD bars/actions.
- Corresponding unit & integration tests under `backend/tests/unit/` and `backend/tests/integration/`.

---

## 14. Recommended Next Engineering Milestone

**Proceed with Milestone M1: Nifty 50 Data Foundation, Test-DB Isolation, Corporate-Action Ingestion, and Split-Safe Feature Construction.**

**Rationale:**
1. **Protects real data immediately:** Fixing `tests/integration/conftest.py` prevents `pytest` from wiping the local PostgreSQL database via `drop_all()`.
2. **Fixes an active correctness bug before multi-instrument scaling:** `DatasetBuilder` currently computes technical features on unadjusted prices; wiring `AdjustedPriceService` cleanly inside `DatasetBuilder` ensures all downstream panel datasets are mathematically sound across Indian stock splits/bonuses.
3. **Eliminates silent PIT failures and survivorship blind spots:** Establishing `index_constituents`, `CorporateActionIngestionService`, NSE holidays, and honest `available_at` handling for fundamentals gives M2 (`PanelDatasetBuilder` + `PanelWalkForwardSplitter`) and M3 (Ridge vs Baselines evaluation) real, auditable Nifty 50 data to test against.

*Audit complete. Awaiting review and approval before implementing Milestone M1.*

