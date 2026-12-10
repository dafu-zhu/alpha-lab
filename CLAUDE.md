# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.
It applies to every agent (Claude Code, Codex, Antigravity, Cursor), interactive or in Paperclip.

## Hard rules (every agent, every session)

1. **BRAIN is read-only.** Only GET requests, only through the approved scripts
   (`scripts/brain_catalog.py`, `scripts/brain_pnl.py`): the field catalog, alpha lists, PnL
   recordsets. Never simulate, submit, create or edit an alpha on BRAIN, and never write code that
   does (no POST to `/simulations` or `/alphas/.../submit`). The user runs every BRAIN simulation:
   prepare the batch (expressions plus settings) as a local file and ask.
2. **No BRAIN-derived data in this repo, which is public.** The field catalog, PnL, alpha
   expressions, the factor pool and any number that came from BRAIN never go into a commit, a PR
   description, a GitHub issue or a PR comment. Keep them local (gitignored) or in the private
   bucket. Paperclip comments are private and may hold them.
3. **Never print credentials:** `.env`, `~/.brain_credentials`, WRDS, ThetaData, Alpaca or AWS
   keys. Don't open those files; the code reads them. Compare keys by hash only.
4. **Never disturb the tradesk jobs on the server** (`~/apps/tradesk`, its containers and timers,
   including the Alpaca options recorder, where a restart is a permanent data gap). Don't stop,
   restart, rebuild, update or edit them, and don't take ThetaData's login from them
   (`scripts/theta_wrapper.py` yields to them).
5. **WRDS connections and server changes need the user's yes,** asked on the task as a
   `request_confirmation` card whose title starts `WRDS: ` or `Server change: `, then wait. A server
   change is installing or changing services, timers, packages, config or containers outside our
   own job containers.
6. **Agents merge on their own, after an independent review; never ask the user** (the user's
   rule, Dec 9; same in event-study and ashare-trader). Open the PR and file "Review PR #<n>" for
   an agent who did not write it (Reviewer; Engineer if Reviewer wrote it). The reviewer merges
   from that review task once the review is clean (`gh pr merge <n> --delete-branch --repo
   dafu-zhu/alpha-lab`); no card. The gate enforces it: a merge passes only on a task whose
   title starts "Review PR #<n>" (or "Re-review"/"Re-check ... PR #<n>"), in Alpha Lab, filed
   by an agent other than the one merging. Never merge from your own task or from a review task
   you filed; never ask the user to merge on GitHub.
   After a merge, delete the branch on GitHub only (`gh pr merge --delete-branch`, then
   `git fetch --prune`). Never remove a task's worktree folder or local branch, yours or another
   agent's (no `git worktree remove`, no `git branch -D`): Paperclip ties each task to its
   folder, and once it is gone every later run on that task fails ("original repository could
   not be verified"), so a merged task can't be closed and everything behind it waits (Dec 6).
   The router removes a finished task's folder a day after the task closes, once the folder is
   clean and its work is on GitHub.
   Scratch files go in `D:\agent-temp\<task id>` (the PC's TEMP folder), never at the top of
   `D:\` or `C:\`: pytest's `--basetemp`, PR-body drafts, one-off scripts, downloads you won't
   keep. Delete your task's folder there before you close the task (the user's rule, Dec 8).
7. **Data stays in the bucket** (`s3://qr-data-2026`): alpha-lab writes only under `alphalab/`,
   never into another dataset. The local mirror is a capped cache; don't bulk-sync to the PC.
8. **Big data jobs never run on the user's PC.** Several agents share it with the user's own
   apps, and one local job using about 22 GB nearly froze it (Dec 6). Anything that loads more
   than a few GB (full-year option archives, multi-year builds, archive scans) runs on the server
   as a long job (`systemd-run --user --unit=al-job-<name> -p Nice=10 -p MemoryMax=3G --collect`,
   one compute job at a time; a download, a unit with `wrds` or `theta` in its name, doesn't
   count, so one compute job may run beside it when `ssh server free -m` shows 3.5 GB available);
   on the PC, work on small samples only. Tests on the PC run with at most 4 workers (`-n 4`;
   `-n auto` starts 16 here): agents' `pytest -n 8` and `-n 4` runs beside other jobs froze the
   PC on Dec 6 and Dec 9. Paperclip caps each process at 8 GB and all agent work at 18 GB, so a
   `MemoryError` on the PC means the job is too big for it: move it to the server, don't retry
   it. If one of our own rules makes a task wait more than an
   hour while others wait on it, ask the user with a card (what it waits for, how long, whether
   to relax the rule) instead of stopping with "no action needed". GitHub goes through
   Paperclip's own `gh` and `git` (the Paperclip GitHub connection): in bash just run them; in
   PowerShell (Codex) call `node "$env:PAPERCLIP_GITHUB_LAUNCHER_DIR/gh" ...` and
   `node "$env:PAPERCLIP_GITHUB_LAUNCHER_DIR/git" push ...` for anything that talks to GitHub.
   Never borrow another login; if GitHub still refuses, say so and stop. Never ask the user to
   log in or merge on GitHub.
9. **When a task can't be done as written, ask; don't dig.** If a rule, a check or a missing input
   makes the task impossible or much bigger than its success criteria, stop after one short
   write-up and ask the user with a card: what blocks it in plain words, why, two or three options
   (relaxing the rule among them) with costs and risks, and your recommendation. At most one run
   on ways around it. Our own rules and checks can be wrong: say so when one looks stricter than
   its purpose needs.
10. **Effort cap.** The router pauses a task after 3 hours of agent time or 6 working runs since
    the user last weighed in, and asks the user whether to keep going. A paused task waits; don't
    work around it. A task that five or more others wait on, blocked for three hours by something
    outside the plan, goes to Lead, who asks the user on a card.

## Working in Paperclip

Paperclip (local, `https://zdf.tail1a5890.ts.net`, project "Alpha Lab") runs this project with the
same team, loop and review rubric as the Event Study Engine (see `CLAUDE.md` in
`dafu-zhu/event-study`). In short:
- **Team:**
  - Engineer (Claude) writes code and does the server and WRDS tasks.
  - Lead (GPT) plans and assigns.
  - Reviewer (Gemini) reviews and analyses.
  - Reporter (Gemini) tells the user in plain words, as phone pushes: a morning brief, a report
    when a phase closes, and a ping when something waits on the user.
  - Engineer 2 (the user's own Claude) works beside Engineer in every project: the router shares
    ready code tasks (todo, no open blocker) that their current holder has not started between
    the two, even ones the other worked on before (continue from its branch and comments), and
    each takes the other's when one is at its usage limit. Coder (Claude via Cursor) and Builder
    (GPT), in that order, stand in when both are at their limits (Developer is paused and out of
    the line), server and WRDS tasks included: one gate (es-gate) holds every model to the same
    rules, and the WRDS and server-change yeses still apply.
- **One task per run.** End every run at a clean point: branch pushed, a handoff comment saying
  what is done, what is next and how to resume.
- **Review:** must-fix is only wrong results, look-ahead, broken tests, a bug fix without a test
  that would have caught its whole class (see "Aim high"), and broken rules (including
  BRAIN-derived data in a diff or PR text). At most three other notes go in one follow-up task.
- **Phases (the Roadmap), the same rule as every project:** phases are numbered 1, 2, 3 with no
  codes or gaps, titled `<n> · <what you get, in 2 to 5 plain words>` with a one-sentence
  description, and are next, now or done. One phase is one milestone: Lead plans it, links every
  task to it (the task's goal), makes a "Delete pass" (see "Aim high") and then "Plan phase
  <n+1>" its last two tasks, and marks it done when its tasks close. Task titles carry no codes. Current phases: 1 · Foundation (done, was M0 to
  M2), 2 · Copy BRAIN's data fields (was M3), 3 · Automated alpha search (was M4),
  4 · Nightly runs and daily picks (was M5). Phase 3 can begin alongside the Phase 2 closeout.

## Aim high: four habits

The same habits as the Event Study Engine (its `CLAUDE.md`, "Aim high"); the user wants
outrageous targets as a habit, not a one-time rewrite. The target is the direction; a task still
stops at its time box and keeps only what passes every test. BRAIN stays read-only throughout.

1. **Every bug fix ships a property test** that would have caught its whole class, not just the
   one case (`hypothesis`; `uv add --dev hypothesis` the first time). Reviewer treats a fix
   without one as must-fix.
2. **Speed before long reruns.** Before rerunning any job that took more than 2 hours, one task
   (under 2 hours) first tries to make it 10x faster, measured on a sample.
3. **A moonshot every night,** alternating with the Event Study Engine: the router files "Pick
   tonight's moonshot" for Lead at midnight (100x faster, delete half, every fixed bug into a
   property test, implicit invariants proved or broken, in rotation). Lead aims it at what hurts
   most, measured, and files one "Moonshot: <target>" task under 2 hours, a standing order with no
   "In my words" or example card. The 8:00 card reports it.
4. **A delete pass at each phase close:** remove what the phase made obsolete, every test passing.

## The goal, checked with the user

Use a human-only `request_confirmation` card with `continuationPolicy: "wake_assignee"` for
each check.

- **The goal page.** Keep `docs/goal.md` to one screen in plain words, with an example of what
  Alpha Lab gives the user. Show the previous and proposed wording on a card and wait for a yes
  before changing the page or publishing its first version.
- **In your own words (Lead).** When a user direction changes the plan, post an "In my words: <one
  line>" card first. Restate the goal, the problem it solves, what will change and when the user
  will see it, with a concrete example. Use "Yes, that's it" and "Not quite" buttons. Wait for a
  yes before acting. On "Not quite", read the user's feedback and restate the direction again.
- **An example before work starts.** Before filing phase tasks or starting a server run expected
  to take more than two hours, post a "When this is done you'll see: <example>" card. Show the
  output in the form the user will see, with concrete names, dates and labeled numbers. State the
  question the output answers in full words. Wait for acceptance before filing or starting work.

## Project Overview

AlphaLab: Local-first alpha research platform that replicates WorldQuant BRAIN's capabilities on a local machine. Goals: (1) mine alphas efficiently for BRAIN submission as a WQ consultant, and (2) use the same alphas to construct live portfolio trading strategies independently. Self-hosted market data infrastructure for US equities using official/authoritative sources. Data stored in flat-file structure on local filesystem.

**Data Coverage:**
- Daily ticks (OHLCV): Alpaca API (2017+)
- Fundamentals: SEC EDGAR JSON API (2009+)
- Security master: Local parquet (data/meta/master/security_master.parquet, checked into repo)

## Alpha Research Context

This section contains domain knowledge that cannot be inferred from code — data strategy decisions, BRAIN compatibility requirements, and submission criteria. Reference this when making implementation decisions.

### Design Principles

1. **BRAIN-compatible semantics.** Every operator and field must behave identically to BRAIN so that alphas developed locally can be copy-pasted into BRAIN (after field name translation) and produce matching results.
2. **Point-in-time correctness.** No lookahead bias. Fundamentals use filing dates, not period-end dates. Restatements are handled.
3. **Historical research first.** Use the retained datasets to build and test the search. A replicated field with a correlation above 0.95 against BRAIN is acceptable.
4. **Monorepo, single package.** All modules live in one repo under `src/alphalab/`. No microservices, no Docker until there's a real deployment need.
5. **Parquet/Arrow native.** All data stored as wide matrices (Date × security_id) in Parquet. No database server.
6. **Alpha-count-driven field prioritization.** When deciding which BRAIN fields to replicate, use BRAIN's "Alphas" column as a crowdsourced feature importance signal. High alpha count = proven signal value. Fields with <50 alphas are low-priority unless there is a specific hypothesis.

### Target Architecture (Planned Modules)

    src/alphalab/
    ├── api/              # Client interface (exists)
    ├── dsl/              # Expression engine (exists)
    ├── data/             # PIT data pipelines
    │   ├── price/        # Alpaca OHLCV (exists)
    │   ├── fundamental/  # SEC EDGAR (exists)
    │   ├── risk/         # model51: beta, correlation, systematic risk (planned, trivial)
    │   ├── analyst/      # analyst4: IBES seed + FMP estimates (planned)
    │   └── news/         # news18: GDELT + Loughran-McDonald sentiment (planned)
    ├── backtest/         # Simulation engine (planned)
    └── brain/
        ├── translator/   # Local field ↔ BRAIN field mapping (planned)
        └── journal/      # Submission tracking, IS/OS logs (planned)

### Development Priorities (in order)

1. **brain/translator** — Field name mapping so alphas can be developed locally and submitted to BRAIN immediately.
2. **brain/journal** — Track submissions, IS/OS results, correlations, notes.
3. **Expand data/ with alternative datasets** — Only as specific alpha hypotheses require.
4. **backtest/** — Local simulation engine matching BRAIN's backtest logic (PnL, turnover, drawdown, Sharpe, fitness).

### Alternative Data Replication Plan

Datasets split into two categories: locally replicable vs. BRAIN-only.

**Replicate locally (build order):**

| BRAIN Dataset | Description | Replication Strategy | Priority |
|---|---|---|---|
| model51 (Systematic Risk) | Rolling beta, correlation, systematic/unsystematic risk vs SPY at 30/60/90/360d windows. Fields have 700-7300+ alphas. | Compute from Alpaca price data (rolling OLS regressions). Trivial. | Highest |
| news12 (US News Data) | Derived price/volume metrics (ATR, VWAP, market cap, EOD prices, standardized moves). NOT NLP sentiment despite the name. Fields have 1000-6000+ alphas. | Compute from existing Alpaca OHLCV + EDGAR fundamentals. Easy. | High |
| analyst4 (Analyst Estimates) | Consensus estimates, revision counts, actuals. Signal concentrates in revision momentum fields (anl4_ady_pu: 5328 alphas). | WRDS/IBES (historical seed) + FMP Starter $19/mo (ongoing). Medium. | High |
| model16 (Fundamental Scores) | Composite quality/momentum/value factor scores. Max 401 alphas per field. | Compute from existing fundamentals. Easy but low value. | Low |
| news18 (RavenPack Sentiment) | NLP-derived news sentiment by event category. Fields have 400-1300 alphas. | GDELT + Loughran-McDonald word lists (academically validated per Wang, Zhang & Zhu 2018). | Medium |

**BRAIN-only (do NOT replicate locally):**

| BRAIN Dataset | Reason |
|---|---|
| socialmedia12 (Social Buzz) | Bigdata.com/RavenPack proprietary ML. No public methodology, no academic blueprint for DIY proxy. Use on BRAIN directly. |
| socialmedia8 (Twitter Sentiment) | Twitter/X API deteriorating. Proprietary smoothing methodology. Use on BRAIN directly. |

### Historical Data Strategy

Use a fixed historical dataset for alpha search. The source options below are reference material for future work. Large datasets are managed via DVC. GitHub stores code and `.dvc` pointers, and the actual `.parquet` files live on private cloud storage. Raw paid-source exports are never committed to Git.

**Premium historical sources**
- WRDS/CRSP — Full price/volume history (1986+), delisting returns, share codes. Security master backbone.
- WRDS/IBES — Analyst consensus estimates, revision counts, individual broker detail. Primary seed for analyst4.
- WRDS/Compustat — Quarterly fundamentals, cross-checked against SEC EDGAR.
- Bloomberg — Short interest, credit ratings, fields unavailable on WRDS.
- Quandl/Nasdaq Data Link — Sharadar fundamentals, institutional holdings, insider transactions.

**Stitching contract:** For any field with a paid historical seed + free ongoing source, document cutover date and validate adjustment methodology alignment (e.g., split/dividend adjustments between CRSP and Alpaca). Use overlap period for correlation validation.

**Free and low-cost sources for future work**
- Price/volume: Alpaca (free, 2017+)
- Fundamentals: SEC EDGAR (free, 2009+)
- Analyst estimates: FMP API Starter ($19/mo) — ~0.90-0.95 correlation with IBES for consensus, ~0.80-0.85 on revision dynamics.
- Sentiment/news: GDELT — only when a specific hypothesis demands it.

### Field Prioritization Strategy

Use BRAIN's "Alphas" column (count of alphas created using each field) as a crowdsourced feature importance signal. Sort fields by alpha count descending. Fields with <50 alphas are low-priority unless there is a specific hypothesis.

**Self-correlation note:** BRAIN's self-correlation check compares against YOUR OWN submitted alphas, not the global pool. High alpha count on a field means proven signal value, not crowding. Multiple alphas on the same high-count field are fine if differentiated (different decay, neutralization, combination logic).

### WQ BRAIN Submission Criteria

When evaluating alpha quality, use these thresholds:
- Sharpe > 1.25 (higher is better but watch for overfitting)
- Turnover: region-dependent, generally 10-70% acceptable
- Fitness > 1.0
- Margin (return per dollar traded) > 0.0025
- Drawdown < 25%
- Low self-correlation with own previously submitted alphas
- Passes sub-universe checks (top 3000, top 1000, etc.)

### Implementation Guardrails

- Do NOT suggest Docker, Kubernetes, microservices, or over-engineering unless specifically asked.
- BRAIN's official API may be used read-only through the approved scripts (hard rule 1); never
  build anything that simulates or submits.
- Prioritize PIT correctness in all data engineering work.
- Respect existing patterns in the repo (polars, Arrow IPC, security_id-based storage).
- Be honest about correlation gaps between free and premium data sources.

## Commands

### Environment Setup
```bash
uv sync

# Required .env variables (see .env.example):
# ALPACA_API_KEY, ALPACA_API_SECRET (for ticks)
# SEC_USER_AGENT (for EDGAR API, e.g., your_name@example.com)
# LOCAL_STORAGE_PATH=/path/to/data (required)
```

**No linting/formatting tools configured.** Style enforcement is manual.
Code quality tools: `uv`, `pytest`. Avoid: `pip`, `black`, `flake8`.

### Testing
```bash
uv run pytest --cov=src/alphalab     # All tests with coverage
uv run pytest -m unit               # Unit tests only (fast)
uv run pytest -m integration        # Integration tests only
uv run pytest tests/unit/collection/test_fundamental.py  # Single file
uv run pytest -n 4                  # Parallel: at most 4 workers on the PC (rule 8)
```

### Data Operations
```bash
# Build security master + calendar
uv run alab --master

# Full backfill (master + all data types)
uv run alab --all --start 2017 --end 2025

# Download specific data types
uv run alab --ticks
uv run alab --fundamental
uv run alab --top-3000
uv run alab --features

# With options
uv run alab --ticks --overwrite --daily-chunk-size 100 --daily-sleep-time 0.5
uv run alab --fundamental --max-workers 25
```

## Architecture

### Core Components

**1. Collection Layer** (`src/alphalab/collection/`)
- `alpaca_ticks.py`: Fetches daily OHLCV data from Alpaca API
- `fundamental.py`: Fetches SEC EDGAR XBRL data (JSON API)
- `models.py`: Data models (TickField, FndDataPoint, DataSource)

**2. Storage Layer** (`src/alphalab/storage/`)
- `pipeline/collectors.py`: Collects data from sources, handles rate limiting
- `pipeline/publishers.py`: Publishes collected data to local storage in Parquet format
- `pipeline/validation.py`: Validates uploaded data completeness
- `clients/local.py`: `LocalStorageClient` (aliased as `StorageClient`) — duck-typed boto3 S3 client for local filesystem (metadata in sidecar `.{filename}.metadata.json`)
- `clients/ticks.py`: `TicksClient` — symbol-based query API with transparent security_id resolution
- `handlers/ticks.py`: `DailyTicksHandler` — orchestrates daily tick uploads per year
- `handlers/fundamental.py`: `FundamentalHandler` — orchestrates fundamental uploads with CIK resolution
- `handlers/top3000.py`: `Top3000Handler` — orchestrates monthly universe uploads
- `utils/cik_resolver.py`: Maps tickers to SEC CIK codes
- `utils/rate_limiter.py`: Rate limiting for API calls

**3. Universe Management** (`src/alphalab/universe/`)
- `current.py`: Fetches current stock universe from Nasdaq Trader
- `historical.py`: Historical universe from local security master parquet
- `manager.py`: Manages universe state, handles symbol changes

**4. Security Master** (`src/alphalab/master/`)
- `security_master.py`: Tracks stocks across symbol changes, mergers, delistings
  - Loads from local parquet only (no WRDS dependency at runtime)
  - Source parquet at `data/meta/master/security_master.parquet` (git-tracked)
  - Working copy at `$LOCAL_STORAGE_PATH/data/meta/master/security_master.parquet`
  - Constructor: `SecurityMaster(local_path=None)` — raises FileNotFoundError if missing
  - Single `update()` method: SEC exchange mapping → Nasdaq universe → OpenFIGI rebrand detection → yfinance GICS classification
  - Schema: security_id, permno, symbol, company, cik, start_date, end_date, exchange, sector, industry, subindustry
- Contains `SymbolNormalizer` for deterministic ticker format conversion
- `configs/morningstar_to_gics.yaml`: Maps yfinance (Morningstar) sector/industry → GICS classification
- `scripts/build_security_master.py` (gitignored): Standalone WRDS build with Compustat GICS

**5. Feature Pipeline** (`src/alphalab/features/`)
- `registry.py`: Central field registry (FieldSpec, ALL_FIELDS, VALID_FIELD_NAMES, get_build_order)
- `builder.py`: `FeatureBuilder` orchestrator — builds all features in dependency order
- `builders/ticks.py`: `TicksFeatureBuilder` — wide tables from raw ticks
- `builders/fundamental.py`: `FundamentalFeatureBuilder` — wide tables with forward-fill
- `builders/groups.py`: `GroupFeatureBuilder` — GICS/exchange group masks
- Output: `data/features/{field}.arrow` (Arrow IPC, cols: timestamp + security_ids)

**6. Alpha DSL** (`src/alphalab/alpha/`)
- `core.py`: `Alpha` class with operator overloading
- `parser.py`: AST-based expression parser, `SafeEvaluator`, internal `_evaluate()`
- `types.py`: Type definitions (`AlphaLike`, `Scalar`)
- Internal module — use `alphalab.api.dsl` for public interface

**7. Public API** (`src/alphalab/api/`)
- `client.py`: `AlphaLabClient` — data access with auto-field loading
- `dsl.py`: `compute()` — standalone DSL for custom DataFrames
- `operators/`: 68 operators (time-series, cross-sectional, group, etc.)

**8. Upload App** (`src/alphalab/storage/`)
- `app.py`: `UploadApp` orchestrates full backfill uploads
- `handlers/features.py`: `FeaturesHandler` — builds feature wide tables

**9. Unified CLI** (`src/alphalab/cli.py`)
- Entry point: `alab` command
- Commands: `--master`, `--all`, `--ticks`, `--fundamental`, `--top-3000`, `--features`

### Data Flow

```
Data Sources → Collection → Validation → Local Storage
```

**Upload Flow:**
1. `UploadApp` fetches universe from Nasdaq FTP (current) or local security master (historical)
2. `DataCollectors` fetch data from sources (Alpaca, SEC)
3. `DataPublishers` write Parquet files to local storage
4. `Validator` checks completeness

### Storage Paths

```
$LOCAL_STORAGE_PATH/
├── data/
│   ├── meta/
│   │   ├── master/
│   │   │   ├── calendar_master.parquet
│   │   │   ├── security_master.parquet
│   │   │   └── prev_universe.json
│   │   └── universe/{YYYY}/{MM}/top3000.txt
│   ├── raw/
│   │   ├── ticks/daily/{security_id}/ticks.parquet
│   │   └── fundamental/{security_id}/fundamental.parquet
│   └── features/{field}.arrow                          ← Arrow IPC wide tables
```

**Storage Strategy:**
- Daily ticks: Single file per security_id, append-merge on upload (read existing → filter year overlap → concat → write)
- Fundamentals: Single file per security_id (keyed by security_id, CIK retained in metadata)
- Universe: Monthly top 3000 symbol lists under `data/meta/universe/`
- Security master: Under `data/meta/master/`

### Key Design Decisions

**1. Security ID-Based Storage**
- Both daily ticks and fundamentals stored under security_id (not symbol/CIK)
- SecurityMaster resolves symbol+date → security_id (tracks business continuity)
- TicksClient provides symbol-based API with transparent security_id resolution
- Session-based caching for symbol lookups (cleared on client reinitialization)

**2. CIK for SEC Collection**
- CIK codes still required for SEC EDGAR API calls (collection layer)
- `CIKResolver` maps tickers to CIKs using SEC company tickers JSON
- CIK stored in local metadata alongside symbol

**3. Symbol Normalization**
- `SymbolNormalizer` converts between symbol formats (e.g., BRKB → BRK.B)
- Uses `SecurityMaster` to verify same security_id before conversion
- Keeps delisted stocks in original format

**4. Parallel Processing**
- Daily ticks: Batch processing with rate limiting (200 symbols/batch, Alpaca)
- Fundamentals: ThreadPoolExecutor with rate limiting (EDGAR API limits)

## Testing

### Test Structure
```
tests/
├── unit/          # Fast, isolated tests (mocked external calls)
├── integration/   # Tests with real storage/SEC (slower)
└── conftest.py    # Shared fixtures, auto-marks unit/integration
```

### Test Markers
- `@pytest.mark.unit`: Fast unit tests (auto-applied to tests/unit/**)
- `@pytest.mark.integration`: Integration tests (auto-applied to tests/integration/**)
- `@pytest.mark.slow`: Slow tests
- `@pytest.mark.external`: Requires external API access

### Common Fixtures (conftest.py)
- `sample_ticker`, `sample_tickers`: Test tickers
- `sample_date`, `sample_date_range`: Test dates
- `sample_year`: Test year (2024)
- `sample_cik`: Apple's CIK (0000320193)

## Critical Files & Configs

**configs/sec_mapping.yaml**
- Maps standardized field names to XBRL tags (SEC EDGAR)
- Used by `fundamental.py` to extract XBRL concepts
- Multiple candidate tags per concept (handles deprecated tags)

**DURATION_CONCEPTS (fundamental.py)**
- Duration concepts (income statement): rev, net_inc, cfo, etc.
- Instant concepts (balance sheet): assets, liab, equity, etc.
- Determines quarterly filtering logic

## Common Patterns

### Adding New Data Collector
1. Create collector class in `collection/` inheriting `DataCollector`
2. Add collector initialization in `DataCollectors` class
3. Add publisher method in `DataPublishers` class
4. Add CLI flags to `storage/cli.py` and `storage/app.py`

### Modifying Storage Paths
1. Update path in `pipeline/publishers.py` (publish methods)
2. Update path in `pipeline/validation.py` (data_exists)
3. Update corresponding client/handler if applicable

## Known Limitations

1. **Fundamentals:** ~75% small-cap coverage (SEC filing requirements)
2. **Historical index constituents:** Not available (survivorship bias)
3. **Fundamental lag:** 45-90 days (SEC filing deadlines)
4. **Daily tick data:** Starts from 2017 (Alpaca limitation)

## Edge Cases

### Symbol Changes
- SecurityMaster tracks security_id across ticker changes
- SymbolNormalizer prevents false matches (e.g., delisted ABCD ≠ ABC.D)
- Historical data kept under original ticker for delisted stocks

### Corporate Actions
- Fundamentals handle share splits via XBRL context (shares outstanding)
- Daily ticks include both raw and adjusted close prices

### Missing Data
- Trading halts: Skip (don't interpolate)
- Data source unavailable: Retry with exponential backoff
- Fundamental filing delays: Expected, tracked separately

## GitHub Actions

| Workflow | Trigger | Description |
|----------|---------|-------------|
| `tests.yml` | Push, PR | pytest + coverage → Codecov (Python 3.12, Ubuntu) |

Secrets documented in `.github/SECRETS.md`.

## Utility Scripts

**Note:** `scripts/` is gitignored. These are one-time/utility scripts not needed at runtime.

- `scripts/build_security_master.py`: Standalone WRDS build → source parquet (Compustat GICS, exchange codes)
- `scripts/xbrl_tag_factory.py`: XBRL tag harvesting, outputs `configs/mapping_suggestions.yaml`
- `scripts/generate_monthly_top3000.py`: Top 3000 universe per month (liquidity-ranked)
- `scripts/test_local_storage.py`: Tests `LocalStorageClient` filesystem backend
- `scripts/trade_calendar.py`: NYSE trading calendar utilities
- `scripts/benchmark_parallel_filing.py`: Benchmarks parallel SEC filing fetches

## Dependencies

Key libraries:
- **polars**: DataFrame processing (faster than pandas for large datasets)
- **requests**: HTTP client for Alpaca, SEC EDGAR
- **pytest**: Testing framework
- **pyarrow**: Parquet I/O

## Performance Notes

- Daily ticks: ~1.2 GB for 5000 symbols × 15 years
- Fundamentals: ~7.5 GB for 5000 symbols × 15 years
- Use threading for I/O-bound operations (local reads/writes)
- Rate limiting: Alpaca API (200 symbols/batch), SEC EDGAR (10 req/sec limit)

## Documentation Style (Quarto)

**Tables:**
- Wrap in `<div class="table-wrapper">` for horizontal scrolling (like code blocks)
- No border lines on containers
- Field/code names use inline code (backticks): `field_name`
- Multi-value cells (e.g., XBRL concepts) use `<br>` for line breaks, not commas

**Navigation:**
- "Next Steps" section only links to subsequent pages, not previous
- Last page in a sequence has no "Next Steps" section

**Column conventions:**
- Field tables: Field (inline code) | other columns...
- Fundamental tables: Field | WQ Field | Description | XBRL Concepts
- Derived tables: Field | Formula | Dependencies | Description
