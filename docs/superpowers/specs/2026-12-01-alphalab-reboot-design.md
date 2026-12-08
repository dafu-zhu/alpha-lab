# AlphaLab reboot: data → BRAIN-faithful simulator → automated alpha search → factor pool → server → daily handoff

Status: for approval (2026-12-01; builder check done, user questions answered). Supersedes the old roadmap/issues. Steps 1–6 are the user's plan; this
document is what a builder plans from.

## 1. Intent

Find WorldQuant BRAIN alphas that pass the **research-consultant** submission tests, faster and with less manual
trial-and-error than the BRAIN web UI allows, and hand the user a short, copy-paste-ready list every day. The user is
not a consultant yet; the system targets the consultant bar so that what it produces stays valid after promotion.

The local system mimics BRAIN end to end: the same field names, the same expression syntax, the same simulation
settings and the same tests, plus a local **factor pool** that plays the role of "my submitted alphas" for
correlation checks. Nothing is submitted to BRAIN by the system: the user pastes expressions into BRAIN, runs them,
and submits.

The same alphas can later drive independent portfolio strategies. The search and local evaluation for this
roadmap use a fixed snapshot of the retained historical datasets.

## 2. Goals, non-goals, anti-goals

Goals
- G1. Retained US-equity datasets from WRDS, TAQ, ThetaData and the lake, normalized in Alpha Lab's private
  Hetzner S3 lake with the source of every value recorded.
- G2. A security master that reconciles CRSP history with the lake master for the research snapshot.
- G3. A local simulator whose results track BRAIN closely enough that local screening predicts BRAIN outcomes.
  Proven on 20 BRAIN calibration alphas (daily PnL already downloaded), then the full 101 Formulaic Alphas run as the
  stability test.
- G4. An automated, hypothesis-driven search that proposes economically motivated alphas, screens them locally with
  BRAIN's consultant tests, and admits survivors to the factor pool.
- G5. A factor pool storing every admitted alpha in exact BRAIN syntax + settings, with rationale, local IS/OS
  results, daily PnL and BRAIN feedback.
- G6. Runs unattended on the Hetzner server; a daily report; the user uploads to BRAIN daily.

Non-goals
- No automated BRAIN simulation or submission. BRAIN API use stays read-only (GET after sign-in).
- No futures research (Databento): BRAIN's visible USA datasets have no futures fields.
- No replication of BRAIN-only datasets (pv13 relationship groupings, socialmedia12/8): used on BRAIN directly.
- No live trading in this project phase.

Anti-goals (would be failure even if "it works")
- Alphas that pass in-sample tests by brute force and die out of sample. BRAIN pays on OS and its own rules say:
  no automation as the *source* of ideas, no heavy parameter/field fishing, alphas must make economic sense.
- Publishing BRAIN-derived material: the alpha-lab GitHub repo is **public**. BRAIN catalog exports, BRAIN PnL,
  pool contents, hypothesis prompts that encode the edge, and personal paths/usernames never go into git.
- Disturbing the tradingview live jobs that share the server and the ThetaData login.
- Overloading BRAIN's API (its rules forbid it).

## 3. Constraints and facts

- **Lake**: `s3://qr-data-2026` (Hetzner Object Storage fsn1, profile `hetzner-fsn1`), owned by the tradingview repo
  (`~/apps/tradingview/datalake/`, docker image `itradespy-datalake`). Lake rules: server-side jobs, write final keys,
  never modify other datasets, a `.meta` per dataset, `available_at` column for point-in-time use.
  alpha-lab's normalized layer lives under `s3://qr-data-2026/alphalab/` (approved; master at `alphalab/master/`).
- **Machines**: develop on the local PC (16 cores, 31 GB). Run on the Hetzner server; the local PC is an accepted
  fallback for heavy jobs.
- **BRAIN consultant tests** (source: brain-mcp-docs `consultant-submission-tests.md`, re-read 2026-12-01), USA:
  - Delay 1: Sharpe > 1.58, fitness > 1.0. Delay 0: Sharpe > 2.69, fitness > 1.5.
  - Turnover > 1% and < 70%.
  - Weight: max single-stock weight < 10%. Also enough stocks must carry weight on enough days each year; the count
    is per universe and not published.
  - Sub-universe (TOPxxx): sub_sharpe ≥ 0.75 · √(sub_size / universe_size) · alpha_sharpe.
  - Self- and production-correlation: PnL correlation < 0.7, or Sharpe ≥ 10% higher than every correlated alpha.
    The correlation window is not published.
  - IS ladder (D1): fail if the full-IS Sharpe < 1.59. Otherwise start at N = 2 years:
    - Fail if Sharpe[N] < 1.59.
    - Pass if Sharpe[N] > PASS[N].
    - Otherwise move to N + 1.

    | N years | 2–5 | 6 | 7 | 8 | 9 | 10 |
    |---|---|---|---|---|---|---|
    | PASS[N] | 2.38 | 2.22 | 2.06 | 1.90 | 1.74 | 1.59 |

    Multiply PASS (not FAIL) by 0.85 when turnover < 30%. Sharpe = √250 · mean/std of daily PnL.
  - Status-message order (first failure wins): weight → correlation → IS ladder bands → fitness → sub-universe.
- **BRAIN settings used by the user so far** (all 20 calibration alphas, from the API):
  - Universe and timing: USA, TOP3000, delay 1, 2019-01-01 → 2023-12-31.
  - Decay 0, neutralization MARKET, truncation 0.08.
  - Pasteurization ON, NaN handling OFF, unit handling VERIFY, max trade/position OFF.
  - PnL is cumulative dollars. Returns are annual PnL / $10M, i.e. a $20M book with $10M per side.
  - 1,236 PnL days vs 1,258 NYSE sessions: the gap is unexplained and the simulator must reproduce it.
- **Research windows** (user decision): BRAIN comparisons on 2019–2023. Local pool: IS 2014-01-01 → 2023-12-31
  (10 years, the IS ladder's full length), OS from 2024-01-01 through the available snapshot, never used for selection.
- **CLAUDE.md is stale** on three points this design changes:
  - BRAIN has an official API; read-only use is approved.
  - Submission criteria are now the consultant ones above.
  - The architecture section describes pre-restructure paths.

## 4. Where things stand (2026-12-01)

Raw pulls into the lake (vendor-shaped, normalized later). Scripts are in `scripts/`, committed on branch
`feature/reboot-data-pulls` (not pushed):

| Pull | Lake prefix | State |
|---|---|---|
| WRDS main: CRSP CIZ (dsf_v2 2009→2026-10-30, names, delists, distributions), CCM, Compustat fundq/funda/company/security/co_hgic/idxcst_his/sec_shortint, IBES (EPS + non-EPS: summary, detail, actuals, surprises, recs, targets), OptionMetrics (secprd, stdopd, vsurfd subset, opvold, reference; ends 2025), RavenPack DJ US equities | `data/wrds_us/` | done, 112 tables, 89 GB with the two rows below |
| WRDS extra: CRSP↔TAQ/OptionMetrics/IBES links, TAQ daily intraday indicators `wrds_iid` 2009–2026 | `data/wrds_us/` | done (RavenPack event-study table: no access) |
| WRDS extra2: Compustat Snapshot PIT (quarterly/annual versions with valid-from/to), cssecurity, Markit securities lending 2009–2026, IBES guidance, CIQ key developments, Thomson insiders, S&P 500 membership, JKP characteristics (USA), 13F | `data/wrds_us/` | running, ~4 h |
| TAQ trades → 1-minute bars, 2010-01 → 2026-11 | `data/equity/taq/bars_1m/` | running, ~1,500/4,243 sessions |
| ThetaData Standard EOD greeks + OI, ~6,500 names in 3 tiers, 2025-10-01 → last session | `data/option/thetadata/universe_eod/` | running under the wrapper; yields to tradingview jobs |
| BRAIN catalog USA/D1/TOP3000: 14 datasets, 4,367 fields with alpha counts and descriptions | `configs/brain_fields/` (local only) | done |
| BRAIN calibration: 20 Alpha101 alphas, screenshot metrics + yearly table + daily PnL from API | `configs/brain_calibration/` (local only) | done |

Code that exists:
- `src/alphalab/dsl`: about 68 operators with numba kernels and a parser.
- `src/alphalab/brain/journal`: SQLite alpha/version/correlation registry.
- `src/alphalab/data`: the Alpaca/EDGAR pipelines, the old security master and the feature builders, which write
  wide `{field}.arrow` tables.
- No simulator or backtester exists.
- 1,106 unit tests pass; 3 fail locally because no master is present.

## 5. Approaches for the search (step 3)

| | A. Template × field grid | B. Genetic programming | C. Hypothesis-driven loop (**chosen**) |
|---|---|---|---|
| How | Fixed templates × fields sorted by alpha count × small parameter grid | Random expressions evolved toward a fitness score | An LLM turns a documented idea plus BRAIN field descriptions into an expression with a stated mechanism. The local simulator scores it; BRAIN-style failure messages drive bounded revisions |
| Throughput | very high | high | lower |
| Economic rationale | weak | none | built in |
| Overfitting risk | medium | very high | lowest, with the guardrails below |
| Crowding | high | varies | lower (spread across datasets) |

The user picked C, with A's systematic variations as a helper, plus five additions (§6.4):
1. Ideas are seeded from published research.
2. Less-crowded fields are preferred.
3. BRAIN results feed back into the system.
4. Only robust candidates are accepted.
5. The output is a short daily list.

A and B are rejected because they work against the anti-goals: they find what passes in-sample and they violate
BRAIN's "no automation as the source of ideas" rule.

## 6. Design

### 6.1 Data (step 1)

**Layers**
1. Raw (`data/...`, lake-owned prefixes): vendor-shaped, as pulled. Never edited.
2. Normalized (`alphalab/...`): alpha-lab's own schema. Tables are named for what they hold, not for the vendor.
   Every row carries `source` (e.g. `crsp_ciz`, `compustat_snapshot`, `thetadata`) and `available_at` (UTC, the
   first moment the value was knowable). Each table's `.meta` records the lineage: raw keys, script, commit, cutover
   dates.
3. Features (`alphalab/features/{brain_field_id}/`): date × sec_id matrices named exactly like BRAIN fields, which
   is what the DSL reads. Delay is applied by the simulator, not baked into features.
   - The format must also hold **VECTOR** fields, i.e. a list per cell. 1,387 of the 4,367 catalog fields are VECTOR:
     800 of news12's 875, 312 in fundamental6, 219 in analyst4, 50 in news18. Choose the format in M1 with that in
     mind.
   - VECTOR fields and the matching `vec_*` operators are built when their dataset comes into scope. Each field's
     list contents are inferred from its description and validated with probe alphas.

**Identity: master** (`alphalab/master/`)
- `sec_id`: the lake master's id (= CRSP PERMNO when CRSP knows the security), so the lake and alpha-lab agree.
- Tables:
  - `securities`: type, issuer, first/last dates.
  - `listings`: ticker, exchange, share class, valid_from/valid_to.
  - `id_map`: sec_id ↔ id_type/id_value with validity and source. id types: permno, permco, gvkey+iid,
    cusip8/9, IBES ticker, OptionMetrics secid, RavenPack entity, TAQ symbol, CIK, FIGI, CIQ companyid,
    Markit dxlid.
  - `classification`: PIT GICS sector/industry/subindustry plus exchange.
  - `corporate_actions`, `calendar` (NYSE sessions).
- History 2010–2020 comes from CRSP CIZ plus the WRDS link tables. Later history comes from the lake master.
  Reconcile the two sources over their overlap (2021-01 → 2026-10) and report disagreements.

**Universes** (`alphalab/universe/top{3000,2000,1000,500,200}/`)
- Daily membership approximating BRAIN's TOPN (liquidity-ranked).
- The exact rule (ranking metric, window, rebalance cadence) is fixed by calibration (§6.2) and, if univ1 exposes
  membership-like fields, by those.

**Normalized panels** (long format, partitioned by year)

| Table | Historical source |
|---|---|
| equity_daily (OHLC, vwap, volume, returns incl. delisting, shares, cap, adjustment factors) | CRSP CIZ to 2026-10-30 |
| fundamentals_pit (item, value, fiscal period, valid_from, valid_to) | Compustat Snapshot PIT (`wrds_csq_pit`/`wrds_csa_pit`). Fall back to fundq + rdq/lag rule only where Snapshot is missing. |
| estimates (consensus, detail, revisions, actuals, surprises, recs, targets, guidance) | IBES |
| options_daily (IV by tenor and delta/moneyness, volume, OI) | OptionMetrics stdopd/vsurfd to 2025-12 and retained ThetaData observations (Q4-2025 overlap for stitching) |
| intraday_1m | TAQ bars 2010 → 2026-11 |
| news_events | RavenPack DJ and CIQ key developments |
| short_interest / securities_lending / insiders / holdings | Compustat sec_shortint, Markit, Thomson insiders, and 13F |

The local snapshot supports pre-screening over the 2014–2023 IS window where coverage is sufficient.
Fields with historical-only coverage carry the `history_only` qualifier in the field map. Search can use
them for periods they cover. Report the last covered session with each out-of-sample result.

**Point-in-time rules**
- Every feature value is usable only from its `available_at`.
- Fundamentals use Snapshot `pitdate1` (e.g. AAPL 2020Q1: rdq 2020-04-30, first visible 2020-05-01).
- IBES uses announcement/activation dates.
- News uses vendor timestamps.
- TAQ bars are available at the session date 20:30 ET.
- ThetaData EOD is available at 18:00 ET.

**Field map** (`configs/field_map.yaml`, committed; recipes only, no BRAIN descriptions)
- One entry per replicated BRAIN field:
  - field id and dataset;
  - recipe (normalized table(s) plus transformation);
  - status: replicated / approximated / brain_only / history_only;
  - validation result.
- Build priority, from datasets the user has and their alpha counts:
  1. pv1, which Alpha101 needs.
  2. fundamental6, analyst4 and model51.
  3. option8/9 and news12 (TAQ minute bars + RavenPack timestamps).
  4. news18 and fundamental2.
  5. model16 and univ1.
  6. pv13 and socialmedia stay BRAIN-only.
- Field validation: BRAIN does not expose field values. A replicated field is validated with probe alphas (e.g.
  `rank(field)`, `ts_zscore(field, 60)`): the user simulates them on BRAIN, and the read-only API fetches their PnL
  (approved 2026-12-01). One sample of probes per recipe family, not one per field. Daily-PnL correlation local vs BRAIN is the validation metric. CLAUDE.md's ">0.95
  correlation" principle applies to the field, measured this way.

### 6.2 Simulator and calibration (step 2)

**Simulator**
- A vectorized simulator in `src/alphalab/sim/` that takes a BRAIN expression plus BRAIN settings and returns daily
  PnL, positions and the BRAIN metric set:
  - Sharpe, annual returns on half-book, turnover;
  - fitness = Sharpe · √(|returns| / max(turnover, 0.125));
  - drawdown, margin, long/short counts, yearly table.
- Settings honoured: region USA, universe TOPN, delay 0/1, decay, neutralization (NONE/MARKET/SECTOR/INDUSTRY/
  SUBINDUSTRY), truncation, pasteurization, NaN handling, unit handling (warn only).
- The book is $20M. The exact step order (decay → neutralize → scale → truncate, and which day's data trades at
  which close) is not documented. The builder determines it by calibration and records it in code comments and a
  calibration report.

**Scope of settings.** Handoffs are USA / delay 1 / TOP3000 only. TOP1000/TOP500 are simulated only for the
sub-universe test. Delay 0 and other universes are out of scope for this phase. BRAIN's delay-0 data cutoff is
undocumented, and each universe needs its own weight-test calibration.

**Calibration** against the 20 BRAIN alphas (2019–2023).

**Coverage gap.** All 20 use decay 0, MARKET, truncation 0.08 and pv1 fields, and none has turnover < 30%. So they
cannot pin down:
- where decay sits in the step order;
- INDUSTRY/SUBINDUSTRY grouping;
- the low-turnover ladder factor;
- fundamental-field timing.

A second, designed calibration batch closes this. It runs a few of the same expressions across the §6.4 settings grid
(decay 4/8, INDUSTRY, SUBINDUSTRY), plus a few low-turnover fundamental/analyst alphas. Its PnL comes through the same
read-only download (`scripts/brain_pnl.py`, approved). Until it exists, the search uses only calibrated settings.

Acceptance, my call (defaults the builder may tighten):

| Check | Tolerance |
|---|---|
| Daily-PnL correlation with BRAIN (alphas with \|Sharpe\| ≥ 0.5) | ≥ 0.85 median, ≥ 0.7 each |
| Sharpe | within ±0.2 |
| Turnover | within ±15% relative |
| Fitness | within ±0.2 |
| Yearly Sharpe sign | matches in ≥ 4 of 5 years |

Report the residual gaps honestly, including data-source effects (CRSP vs BRAIN's own data).

**Stability test**: all 101 Formulaic Alphas parse and simulate over 2010 → latest on TOP3000. No crashes, no
all-NaN outputs, deterministic reruns. Runtime is recorded; the target is ≤ 10 s per alpha on the local PC. Results
are stored as a baseline table. This closes step 2.

### 6.3 Test suite

`src/alphalab/brain/tests.py` encodes §3's consultant tests exactly (thresholds in a config file transcribed from
the source page), returning BRAIN-style pass/fail lines and the first-failure status message.

Details left to calibration:
- **IS ladder.** Sharpe[N] = the most recent N years of the IS window. Confirm against the BRAIN UI's
  "Check IS Sharpe" behaviour.
- **Weight test counts.** BRAIN doesn't publish the stock-count rule. Calibrate it from BRAIN's pass/fail on pool
  alphas the user checks.
- **Correlation window.** Configurable, default the most recent 4 years of daily PnL, revised when BRAIN feedback
  disagrees.

Production correlation cannot be computed locally (other users' alphas are invisible). It is learned from feedback
(§6.4).

### 6.4 Search loop (step 3)

One run = a budgeted batch of hypotheses.

1. **Idea sources** (seeded, cited):
   - JKP's ~150 published characteristics, each with its paper.
   - BRAIN field descriptions plus alpha counts from the catalog.
   - BRAIN's own documentation of alpha ideas.
   - Later, the user's own ideas.
2. **Hypothesis card** (stored):
   - id, statement, economic mechanism, citation;
   - BRAIN fields, expected sign, horizon;
   - template family, variant budget.

   Cards are stored with their run (`alphalab.search.run_state`, private: `alphalab/search/runs/<run_id>/run.db`):
   the snapshot id with a fingerprint per input field, the base settings, the run budget, and one checkpoint per
   trial (expression, settings, snapshot identity, status, result). A stopped run resumes without repeating a
   finished trial or charging one twice, and a run folder reopened under another configuration is refused.
3. **Generation**: an LLM writes the base BRAIN expression from the card, restricted to the operators *this account*
   can use and to field ids. The operator list comes from BRAIN's read-only `GET /operators`, exported with the
   catalog; that is the same approval as the catalog export. A parser and unit check reject invalid expressions
   before simulation, and expressions are checked against the operators the local DSL implements.

   Idea and rule sources: https://github.com/Lovevaishnav0820/brain-mcp-docs (consultant tests, dos and don'ts,
   alpha-idea pages).
4. **Variants**: a fixed small set, at most 24 per hypothesis:
   - windows from {5, 20, 60, 120, 252};
   - decay from {0, 4, 8};
   - neutralization from {MARKET, INDUSTRY, SUBINDUSTRY}.

   Every variant tried is counted against the card.

   Steps 3 and 4 live in `alphalab.search.generation`. A provider answers a structured request with one JSON
   object: an expression whose main lookback is written as `WINDOW`, the base window, a rationale and the expected
   sign. The answer is checked at every grid window (BRAIN syntax, operators, fields, a dry run through the DSL).
   Look-ahead is refused in every branch, whatever the data: each lookback and offset must be a fixed whole number,
   at least 0, worked out exactly as the evaluator does, and no operator may be renamed. As a second guard, values
   on earlier sessions of the dry run must not change when later sessions are added.
   Variants run nearest-first from the base, duplicates count once, and the list stops at the card's trial cap and
   never above 24; a grid may only narrow the approved values.
   Each candidate keeps its rationale, sign and citation. The generation is saved with the run, so a resumed run
   does not ask the provider again. The first cards come from a few published ideas (price, volume, fundamentals)
   whose generic inputs a private local file binds to field ids.
5. **Screening**, cheap to expensive, in BRAIN's status order: weight → correlation vs pool → IS ladder → fitness →
   sub-universe (TOP1000/TOP500) → turnover.
6. **Robustness gates**, all required:
   - The chosen variant's neighbours (adjacent window, adjacent neutralization) also clear 0.85 × the ladder, so the
     result is a plateau, not a spike.
   - The sign matches the hypothesis.
   - Each of the last 5 IS years has positive Sharpe, or at most one non-positive year.

   Steps 5 and 6 and the ranking live in `alphalab.search.screening`. Each candidate runs on the selection window
   only, as a checkpointed trial of the run, and records every check line, BRAIN's status message and its first
   failing check. That order follows `brain/checks.py` (turnover before sub-universe), so the first failure always
   matches BRAIN's message. A neighbour is a declared variant one grid step away in window or neutralization; one
   declared but not screened fails the plateau gate. "0.85 × the ladder" scales the ladder's PASS bars and keeps its
   FAIL bar (1.59), as BRAIN's status bands do. The selection window is the snapshot's fixed 2014–2023, which no caller
   can widen. Screening and ranking refuse any input dated outside it, pool members' IS PnL included. A run compares
   every screen with the pool members and check config it first used, and with their IS PnL and Sharpe as they were,
   so a resumed run never mixes pool states or pools. The correlation decision uses the configured cutoff and Sharpe
   margin. Eligible candidates are ordered by the pool score of step 9 (trials charged to the card in the
   run, max correlation to submitted alphas); a trial two cards share is ranked once, for the card it was charged to,
   with that card's sign; ties go to the variant fewest grid steps from its base.

   The held-out results live in `alphalab.search.holdout`. A finished run's eligible candidates are frozen with the
   run, in rank order, with their settings and in-sample screen evidence, before any held-out session is read. The
   freeze ranks the run's own selection records, so held-out outcomes cannot change the IDs or their order. Each
   frozen candidate then runs on the snapshot's actual holdout (2024 through its last session with returns). The run
   records the first and last session with positions, the Sharpe and the turnover, and says when coverage is
   insufficient: no holdout, a missing field, or positions on fewer than 250 sessions. The candidate is then added to
   the private pool and admitted on its selection-period checks and selection PnL; held-out numbers play no part in
   admission. A pool entry for the same alpha written from other evidence (another run or window) is left as it is
   and reported as existing. The run is bound to its holdout before any pool write, so a measure that is interrupted
   resumes on the same holdout, without running a recorded candidate again or adding a pool entry twice.
7. **Revision**: on failure, the LLM gets the BRAIN-style message plus metrics and proposes at most 3 targeted
   revisions per card (e.g. decay for turnover, ranking for concentration, group neutralization for crowding).
8. **Crowding prior**:
   - Soft preference for fields with roughly 50–1,000 BRAIN alphas.
   - Field/template combinations that fail BRAIN's production correlation (from feedback) are down-weighted in
     future runs.
9. **Ranking for the daily list**: Sharpe and fitness margin above thresholds, penalized by trials per card and by
   max correlation to BRAIN-submitted alphas.

**LLM channel** (user decision 2026-12-01): the user's subscriptions, no API billing.

1. **Primary: Claude Code headless on the user's Claude subscription (OAuth).**
   - Called as `claude -p ... --output-format stream-json --verbose`. The single-turn, tool-less generation call uses
     `--max-turns 1` and `--no-session-persistence`, with JSON-schema output where useful.
   - Run from a neutral working directory with a clean configuration: no user hooks, plugins, skills or global
     CLAUDE.md. A test call with the user's full setup loaded cost the equivalent of $0.21 for a one-word reply.
   - Never with `ANTHROPIC_API_KEY` set (that would bill an API key) and never with `--bare` (which ignores OAuth).
2. **Usage gate at 80%.** Each call's stream carries a `rate_limit_event` with
   `rate_limit_info.unifiedWindows.<window>.utilization` (0–1) and `resetsAt`. A test on 2026-12-01 showed
   `five_hour` at 0.11. When any window reaches ≥ 0.80, the router stops using Claude until that window's `resetsAt`.
   - The event is not in the public docs, so it may change. The router therefore also fails over on the CLI's limit
     messages ("You've hit your session/weekly limit", "You've used NN% …") and keeps its own per-window call/token
     ledger as a third signal.
   - Overage is disabled on the account (`overageStatus: rejected`, `org_level_disabled`), so a limit can never turn
     into extra billing.
   - The 5-hour window includes the user's own interactive use, which is why nightly runs are scheduled overnight.
3. **Fallback: OpenAI Codex CLI on the user's ChatGPT account.** Called as `codex exec`; installed and logged in with
   ChatGPT on the PC (codex-cli 0.166.0). Same prompts and output schema. If Codex also reports its limit, the run
   stops cleanly: card state is saved and the run resumes the next night.
4. **Routing.** Every call records its provider in the card history, so yield per provider is measurable. Both
   providers' outputs pass the same parser, unit check and simulator gates. Nothing an LLM writes is trusted without
   them.

   This lives in `alphalab.search.providers`. Each call runs in a fresh empty folder, with API keys removed from
   its environment; Claude also runs with `--safe-mode --tools ""` and a short system prompt.
   - Before a prompt is sent, the CLI's own login check (`claude auth status --json`, `codex login status`) must
     show the subscription login. Any other login, an API key included, closes that provider for the run. Claude's
     answer counts only from a session whose stream shows no API key.
   - A refused answer raises the same error type with a fixed message naming the provider and what was wrong, never
     the answer. The checks' own messages go, keys removed, only to the private log.
   - Every call goes to the run's private log: provider, outcome, usage windows, tokens, and the gate after the call.
     An accepted generation and its log entry are written in one transaction, as are a stop and its reason. If that
     write fails, the call is still logged as `unsaved`, with its closure, when the log can be written.
   - When every provider is closed, the router stops the run and logs the stop. A resumed run keeps a closure whose
     reset time is still ahead.
5. **Caveat** (from Anthropic's published terms). Subscription limits "assume ordinary, individual usage". A nightly
   personal generator on the user's own machine is not the prohibited third-party case, but it is automated use.
   Keeping volume moderate (the 80% gate does this) is part of the design.

Calls are synchronous, so the loop is a plain resumable state machine per card. Start with 20–40 hypotheses a night,
measure yield (pooled per hypothesis), then scale up to whatever the 80% gate allows.

### 6.5 Factor pool (step 4)

- **Where**: private only.
  - Registry: extend `brain/journal` (SQLite) on the server, backed up nightly to `s3://.../alphalab/pool/`.
  - Daily PnL series: parquet under the same prefix.
  - Nothing from the pool is ever committed.
- **Record**:
  - pool id;
  - expression, verbatim BRAIN syntax;
  - BRAIN settings block (the UI's field names);
  - hypothesis card and rationale;
  - BRAIN fields used;
  - local IS metrics and yearly table (2014–2023), local OS metrics (2024 →);
  - every test line;
  - max correlation and to which member;
  - trial count;
  - lifecycle status: candidate → pooled → handed_off → brain_checked (BRAIN's numbers and check results) →
    submitted | rejected;
  - OS tracking.
- **Admission rule** = BRAIN's self-correlation rule against all pooled alphas: max PnL correlation < 0.7, or Sharpe
  ≥ 1.1 × every correlated member.
- **Two sets**:
  - *pooled*: everything admitted locally.
  - *brain_submitted*: what the user actually submitted. BRAIN's own self-correlation is against this set, so the
    daily list prefers candidates uncorrelated with it. It starts **empty**: no BRAIN submissions as of 2026-12-01.
    The daily feedback fetch adds alphas as the user submits them.
- **Export**: `alab pool today` prints the day's top 3–5 entries, each with:
  - expression;
  - a settings block to paste field by field;
  - the rationale;
  - local numbers.

  `alab pool show <id>` and `alab pool record <id> ...` provide manual feedback when API feedback is off.

### 6.6 Server runtime (step 5)

**Measured server capacity (2026-12-01).** 4 cores, 7 GB RAM (~3 GB free) and 45 GB free disk, shared with ~10
tradingview/lake timers and the live recorders. That fits data jobs, not a search loop that holds TOP3000 × 16-year
feature matrices and runs thousands of simulations.

**Split**

| Where | What |
|---|---|
| Server | Hosts the S3 research snapshot. Any necessary builds from retained history follow the resource limits in CLAUDE.md. |
| Local PC (16 cores, 31 GB) | Search, OS tracking of pooled alphas, pool admission, report. Runs nightly as a Windows Task Scheduler job with "run as soon as possible after a missed start", so a night with the PC off is caught up, not lost. The user approved running on the PC. |

- Both sides use the same uv-managed code and the same S3 state. The pool registry lives on the side that writes it
  (the PC), with nightly S3 backup.
- Moving the search to the server later (step 5 proper) is a scheduler change, not a code change, once the server is
  larger.
- No Docker (per the CLAUDE.md guardrail); the lake's docker image stays the lake's.

**Nightly sequence**
1. Run the search within budget against the research snapshot.
2. Apply pool admission checks and save the results.
3. Write the report, including the out-of-sample assessment on the retained data.

### 6.7 Daily handoff and monitoring (step 6)

The daily report (markdown in `s3://.../alphalab/reports/date=D/`, optionally pushed as a notification) covers:
- the handoff list;
- pool growth, and yield per hypothesis source;
- available OS performance of pooled and submitted alphas (rolling Sharpe vs IS);
- snapshot coverage and gaps;
- job health;
- LLM spend.

BRAIN feedback (approved 2026-12-01): a daily read-only GET of the user's alpha list matches handed-off expressions and
records BRAIN's IS numbers and check results automatically, including prod-correlation outcomes. That is the only
way the crowding prior learns. `alab pool record` remains for manual corrections.

## 7. Decided by the user

- Scope: the retained US-stock history. Futures are outside this research scope.
- Storage in the Hetzner lake. Own source-agnostic schema with the source remembered. Develop locally, run on the
  server.
- Security master: lake master plus CRSP history under `alphalab/master/`.
- The historical options snapshot uses ThetaData coverage after OptionMetrics' retained history.
- Step 2 uses the 101 Formulaic Alphas. Calibration on BRAIN 2019–2023 (20 alphas, screenshots plus API PnL).
- Consultant criteria. Local IS covers 2014–2023 and OS uses the available snapshot from 2024 onward.
- Own pool with BRAIN names and syntax. BRAIN's correlation method is used as the approximation. No direct BRAIN
  submission.
- Step 3 approach C with the five additions. Read-only BRAIN API for the catalog and calibration PnL.
- 2026-12-01 answers:
  - The user runs a second one-time batch of about 40 BRAIN simulations (settings-grid calibration plus field
    probes). There are no screenshots any more: `scripts/brain_pnl.py` finds the simulations on the account and
    downloads PnL, metrics and test results read-only.
  - Daily read-only feedback fetch of the user's alpha list, for check results and the crowding prior.
  - No BRAIN submissions yet.
  - LLM: Claude Code on the user's subscription (OAuth) until 80% of a usage window, then Codex on the user's ChatGPT
    account (§6.4).

## 8. My calls (please check)

1. BRAIN-derived data, the pool and personal identifiers stay out of the public repo (configs added to
   `.gitignore`). Unused WRDS-grid scripts with the username are not committed.
2. The WRDS extra2 pull (Snapshot PIT, Markit, guidance, keydev, insiders, S&P 500, JKP, 13F), based on "include
   all possible data". Denied: Zacks, Estimize, FactSet, FINRA short interest.
3. `sec_id` = the lake master id; features are wide matrices named by BRAIN field id.
4. Calibration tolerances (§6.2), variant grid and caps (§6.4), robustness gates, correlation window default 4 years.
5. Search, OS tracking and the pool run on the local PC (the server is 4 cores / 7 GB, shared). The server does data
   jobs under systemd + uv; no Docker.
6. Handoffs are USA / D1 / TOP3000 only; delay 0 and other universes are out of this phase.
7. VECTOR fields are in scope but built with their datasets. The feature format must allow them from M1.
8. The operator list comes from BRAIN's read-only `GET /operators`, treated as part of the approved catalog export.
9. Until a second calibration batch exists, the search uses only the settings the first batch calibrated.

## 9. Left to the builder

- The exact simulator step order and delay convention, the TOPN rule and the 1,236-day PnL calendar, all by
  calibration.
- Normalized table schemas beyond the columns named here; partitioning; the local feature cache format.
- ATM IV by tenor from ThetaData contract-level greeks, matched to stdopd on the Q4-2025 overlap.
- Prompt design for generation and revision.
- Report layout.

## 10. Questions for the user

None open. Q1 (BRAIN time and read-only API scope) and Q2 (LLM channel) were answered 2026-12-01 (§7).

## 11. Build order

| Milestone | Content | Closes |
|---|---|---|
| M0 | Verify the retained pulls with manifests, row counts and spot checks | step 1 (raw) |
| M1 | Master + universes + equity_daily + pv1 features; simulator; calibration report; Alpha101 baseline | step 2 |
| M2 | Test suite; pool registry, admission and export CLI | step 4 core |
| M3 | fundamentals_pit → fundamental6, estimates → analyst4, model51; probe-alpha validation | step 1 (normalized, core) |
| M4 | Search loop v1 locally: cards from JKP + catalog, generation, variants, screening, revision | step 3 |
| M5 | Server deployment, nightly timers, daily report, BRAIN feedback | steps 5–6 |

Additional options, news and intraday features can be considered separately after this roadmap.
