"""Unified CLI for AlphaLab.

Commands:
    alab --master               Build security_master + calendar_master
    alab --all                  Master build + download all data
    alab --ticks                Download daily ticks only
    alab --fundamental          Download fundamentals only
    alab --top-3000             Download top 3000 universe only
    alab --features             Build feature wide tables only
    alab lake verify            Check raw data pulls in the lake (exit 1 on FAIL)
    alab cache prune            Shrink the local mirror (an S3 cache) under ALPHALAB_CACHE_GB (default 20) ([--max-gb N] [--raw])
    alab build master           Build alphalab master from lake + CRSP, upload to alphalab/master/
    alab build equity-daily     Build equity_daily panel (CRSP CIZ + TAQ vwap), upload to alphalab/panel/
    alab build universe         Build TOPN universes from equity_daily, upload to alphalab/universe/
    alab build universe-sp500   Build TOPSP500 from the CRSP S&P 500 membership archive, upload to alphalab/universe/topsp500/
    alab build features         Build BRAIN pv1 wide features (--dataset pv1|fundamental6 (+ its VECTOR fields)|fundamental2|analyst4|model51|option8|option9|news18|pv13 [--years 2009-2026]; option8: [--workers 1 --skew-buckets 64 --skew-chunk-rows 1000000]), upload to alphalab/features/
    alab pool add|today|show|record  Private factor pool: evaluate and admit, daily BRAIN-UI export, inspect, record feedback
    alab search run             One budgeted alpha search on the historical snapshot: generate, screen, revise, freeze the shortlist (--run-id R --snapshot S --hypotheses F|--binding F --budget N --trial-cap K, or --run-id R --resume); exit 3 stopped, 130 interrupted
    alab search report          Private report of a finished run: measure its shortlist on the holdout, write report.md/.json beside its records (--run-id R [--out DIR] [--no-measure])
    alab search nightly         One scheduled date: run or resume its one checkpoint, write and check its report, publish report.md/.json and status.md/.json to the private alphalab/reports/date=D/ ([--date D] [--run-id R] + the search run options); exit 3 stopped, 130 interrupted
    alab search brief           The Reporter's input for a date: its state, picks, stage and next action, last complete date, expiring signed links ([--date D] [--link-hours H] [--out FILE])
    alab sim calibrate         Grid-search simulator conventions against BRAIN ([--grid-size smoke] [--dry-run] [--resume]); exit 1 on FAIL
    alab sim alpha101           Simulate the 101 Formulaic Alphas, write/upload alphalab/reports/alpha101_baseline_<date>.parquet ([--smoke]); exit 1 unless all run and trade
"""

import argparse
import datetime as dt
import os
import shutil
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # first, so .env can set _RJEM_MALLOC_CONF below; it never overrides a shell or systemd value

# Polars configures its bundled jemalloc with dirty_decay_ms:500,muzzy_decay_ms:-1, so freed memory is never fully
# handed back, and under the server's MemoryMax=3G that retention, not live data, runs a build out of memory (the
# option8 skew build of 2022 was killed at 3.0 GB; with eager purging a 5M-row part plus a year's spot prices takes
# 0.48 GB instead of 1.07 GB). muzzy_decay_ms:0 is the part that fixes that. Freed pages stay reusable for about a
# second (dirty_decay_ms:1000) before they go back: handing them back at once (dirty_decay_ms:0) made the kernel
# fault in and zero fresh pages all the time, and the 2022 skew build spent more time in the kernel than in polars
# (ENG-516: 211 s system time, 143 s wall; with 1000, 82 s and 92 s, peak 1.40 -> 1.58 GB). Polars appends this
# variable to its own settings when it loads, so these win; it is read once, so it is set before any polars import
# (keep polars out of this module's top-level imports). A value from the shell, systemd or .env is kept.
os.environ.setdefault("_RJEM_MALLOC_CONF", "background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:0")

import requests


def _get_local_storage_path() -> Path:
    """Get LOCAL_STORAGE_PATH or raise."""
    base = os.getenv("LOCAL_STORAGE_PATH", "")
    if not base:
        raise ValueError("LOCAL_STORAGE_PATH environment variable required")
    return Path(os.path.expanduser(base))


def _build_master(logger) -> None:
    """Build security_master + calendar_master under LOCAL_STORAGE_PATH."""
    from alphalab.data.master.security_master import SecurityMaster

    storage = _get_local_storage_path()
    master_dir = storage / "data" / "meta" / "master"
    master_dir.mkdir(parents=True, exist_ok=True)

    # --- Security Master ---
    source = Path(__file__).resolve().parent / "data" / "_seed" / "security_master.parquet"
    working = master_dir / "security_master.parquet"

    if not working.exists():
        if source.exists():
            shutil.copy2(str(source), str(working))
        else:
            raise FileNotFoundError(
                f"No source parquet at {source}. "
                "Run: python scripts/build_security_master.py"
            )

    print("Building security_master...", end=" ", flush=True)
    start_time = time.time()
    master = SecurityMaster(local_path=working)
    result = master.update()
    master.save_local(working)
    elapsed = time.time() - start_time
    print(f"done ({len(master.master_tb)} rows, {result['extended']} extended, {elapsed:.1f}s)")

    # --- Calendar Master ---
    calendar_path = master_dir / "calendar_master.parquet"
    _build_calendar_master(calendar_path, logger)


def _build_calendar_master(output_path: Path, logger) -> None:
    """Fetch NYSE trading calendar from Alpaca API and save as parquet."""
    import polars as pl

    api_key = os.getenv("ALPACA_API_KEY")
    api_secret = os.getenv("ALPACA_API_SECRET")
    if not api_key or not api_secret:
        print("error: ALPACA_API_KEY and ALPACA_API_SECRET required")
        return

    headers = {
        "accept": "application/json",
        "APCA-API-KEY-ID": api_key,
        "APCA-API-SECRET-KEY": api_secret,
    }

    params = {
        "start": "2009-01-01T00:00:00Z",
        "end": "2029-12-31T00:00:00Z",
        "date_type": "TRADING",
    }

    print("Building calendar_master...", end=" ", flush=True)
    start_time = time.time()
    resp = requests.get(
        "https://paper-api.alpaca.markets/v2/calendar",
        headers=headers,
        params=params,
    )
    resp.raise_for_status()
    data = resp.json()

    dates = [
        dt.datetime.strptime(entry["date"], "%Y-%m-%d").date()
        for entry in data
    ]

    df = pl.DataFrame({"timestamp": dates})
    df.write_parquet(output_path)
    elapsed = time.time() - start_time
    print(f"done ({len(dates)} days, {elapsed:.1f}s)")


def _download(args, logger) -> None:
    """Run data download pipeline."""
    from alphalab.data.pipeline.app import UploadApp

    app = UploadApp(start_year=args.start)
    try:
        app.run(
            start_year=args.start,
            end_year=args.end,
            max_workers=args.max_workers,
            overwrite=args.overwrite,
            daily_chunk_size=args.daily_chunk_size,
            daily_sleep_time=args.daily_sleep_time,
            run_fundamental=args.fundamental or args.all,
            run_daily_ticks=args.ticks or args.all,
            run_top_3000=args.top_3000 or args.all,
            run_features=args.features or args.all,
            run_all=False,
        )
    finally:
        app.close()


def _cmd_lake_verify(args) -> int:
    from alphalab.lake import verify

    return verify.cli_verify()


def _cmd_build_master(args) -> int:
    import logging

    import polars as pl

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from alphalab.build.master import build_master
    from alphalab.lake.client import LakeClient

    client = LakeClient.from_env()
    paths = build_master(client)
    for name, path in paths.items():
        print(f"{name}: {pl.scan_parquet(path).select(pl.len()).collect().item():,} rows")
    return 0


def _cmd_build_equity_daily(args) -> int:
    import logging

    import polars as pl

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from alphalab.build.equity_daily import build_equity_daily
    from alphalab.lake.client import LakeClient

    client = LakeClient.from_env()
    for path in build_equity_daily(client):
        print(f"{path.name}: {pl.scan_parquet(path).select(pl.len()).collect().item():,} rows")
    return 0


def _cmd_build_universe(args) -> int:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from alphalab.build.universe import build_universe, rule_meta
    from alphalab.lake.client import LakeClient
    from alphalab.sim.settings import Conventions

    rule = Conventions.load().universe_rule  # the calibrated rule the simulator checks universe files against
    print(f"universe rule (configs/sim_conventions.yaml): {rule_meta(rule)}")
    client = LakeClient.from_env()
    universes, paths = build_universe(client, rule=rule)
    for n, df in universes.items():
        print(f"top{n}: {df.height:,} rows, {df['date'].n_unique():,} sessions")
    print(f"{len(paths)} files written")
    return 0


def _cmd_build_universe_sp500(args) -> int:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from alphalab.build.universe import build_sp500_universe
    from alphalab.lake.client import LakeClient

    members, paths = build_sp500_universe(LakeClient.from_env())
    print(f"topsp500: {members.height:,} rows, {members['date'].n_unique():,} sessions, {len(paths)} files written")
    return 0


def _parse_years(text: str) -> range:
    lo, _, hi = text.partition("-")
    return range(int(lo), int(hi or lo) + 1)


def _configure_build_features(parser) -> None:
    parser.add_argument("--dataset", required=True, choices=["pv1", "fundamental6", "fundamental2", "analyst4", "model51", "option8", "option9", "news18", "pv13"], help="Feature dataset to build")
    parser.add_argument("--years", default="2009-2026", help="Year or inclusive range, e.g. 2009-2026")
    parser.add_argument("--fields", help="Comma-separated subset of fields to rebuild (default: all)")
    skew = parser.add_argument_group("option8 skew memory (defaults fit the server's MemoryMax=3G; values unchanged)")
    skew.add_argument("--workers", type=int, help="Archive parts read at a time (default 1)")
    skew.add_argument("--skew-buckets", type=int, help="Secid buckets for the year's combine (default 64)")
    skew.add_argument("--skew-chunk-rows", type=int, help="Rows of a part per bracket pass (default 1000000)")


def _cmd_build_features(args) -> int:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from alphalab.lake.client import LakeClient

    if args.dataset == "fundamental6":
        from alphalab.build.features_fnd6 import build_features_fnd6 as build
    elif args.dataset == "analyst4":
        from alphalab.build.features_anl4 import build_features_anl4 as build
    elif args.dataset == "model51":
        from alphalab.build.features_model51 import build_features_model51 as build
    elif args.dataset == "option8":
        from alphalab.build.features_option8 import build_features_option8 as build
    elif args.dataset == "option9":
        from alphalab.build.features_option9 import build_features_option9 as build
    elif args.dataset == "news18":
        from alphalab.build.features_news18 import build_features_news18 as build
    elif args.dataset == "fundamental2":
        from alphalab.build.features_fnd2 import build_features_fnd2 as build
    elif args.dataset == "pv13":
        from alphalab.build.features_pv13 import build_features_pv13 as build
    else:
        from alphalab.build.features_pv1 import build_features_pv1 as build

    skew = {k: v for k, v in (("workers", args.workers), ("skew_buckets", args.skew_buckets),
                              ("skew_chunk_rows", args.skew_chunk_rows)) if v is not None}
    if skew and args.dataset != "option8":
        raise SystemExit(f"--workers/--skew-buckets/--skew-chunk-rows apply to --dataset option8 only, not {args.dataset}")
    client, years = LakeClient.from_env(), _parse_years(args.years)
    fields = set(args.fields.split(",")) if args.fields else None
    names = build(client, years, fields, **skew)
    if args.dataset == "fundamental6":  # the VECTOR (compustat_events) fields follow the MATRIX ones
        from alphalab.build.features_vector import build_features_vector

        names += build_features_vector(client, years, fields)
    print(f"{len(names)} fields written: {', '.join(names)}")
    _tidy_cache(client)
    return 0


def _tidy_cache(client) -> None:
    """After a build: drop the raw source copies (``data/``, all in S3) and keep the mirror under the cache cap."""
    n, freed = client.evict_mirrored("data/")
    m, freed2, held = client.prune()
    print(f"cache: evicted {n} raw source file(s) ({freed / 1024 ** 3:.1f} GB), pruned {m} ({freed2 / 1024 ** 3:.1f} GB); "
          f"{held / 1024 ** 3:.1f} GB held locally")


def _cmd_build_fundamentals(args) -> int:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from alphalab.build.fundamentals_pit import build_fundamentals
    from alphalab.lake.client import LakeClient

    client = LakeClient.from_env()
    counts, paths = build_fundamentals(client)
    for table, n in counts.items():
        print(f"table={table}: {n:,} rows")
    print(f"{len(paths)} files written")
    _tidy_cache(client)
    return 0


def _estimates_tables(text: str) -> list[str]:
    from alphalab.build.estimates import TABLES

    names = [t.strip() for t in text.split(",") if t.strip()]
    bad = [t for t in names if t not in TABLES]
    if not names or bad:
        raise argparse.ArgumentTypeError(f"unknown table(s) {', '.join(bad) or text!r}; valid: {', '.join(TABLES)}")
    return names


def _configure_build_estimates(parser) -> None:
    parser.add_argument("--tables", type=_estimates_tables, default=None,
                        help="Comma-separated tables to build (default: all), e.g. to resume a failed run: "
                             "consensus,detail,actuals,guidance,recs,targets,surprise")


def _cmd_build_estimates(args) -> int:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from alphalab.build.estimates import build_estimates_lake
    from alphalab.lake.client import LakeClient

    counts, paths = build_estimates_lake(LakeClient.from_env(), getattr(args, "tables", None))
    for name, n in counts.items():
        print(f"{name}: {n:,} rows")
    print(f"{len(paths)} files written")
    return 0


def _configure_sim_calibrate(parser) -> None:
    parser.add_argument("--grid-size", choices=["full", "smoke"], default="full",
                        help="full: vwap_source x price_adjustment x universe rule (12); smoke: price_adjustment (2)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Do not write configs/sim_conventions.yaml (the report is still written)")
    parser.add_argument("--workers", type=int, default=None,
                        help="Worker processes (default: as many as fit min(20 GB, available memory) at ~6.5 GB each)")
    parser.add_argument("--resume", action="store_true",
                        help="Continue the latest run file, skipping (conventions, alpha) pairs already finished")


def _cmd_sim_calibrate(args) -> int:
    from alphalab.sim.calibrate import run

    return run(grid_size=args.grid_size, dry_run=args.dry_run, workers=args.workers, resume=args.resume)


def _configure_sim_alpha101(parser) -> None:
    parser.add_argument("--smoke", action="store_true",
                        help="Only A001, A012, A101 over 2019; writes alpha101_baseline_<date>_smoke.parquet, no upload")


def _cmd_sim_alpha101(args) -> int:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from alphalab.sim.alpha101 import run

    return run(smoke=args.smoke)


def _configure_fields_probes(parser) -> None:
    parser.add_argument("--per-family", type=int, default=3,
                        help="Built fields probed per family (top by alphaCount); fewer (2, then 1) when the batch "
                             "would exceed 120 probes")
    parser.add_argument("--batch", default="batch6", help="Batch name: writes <name>.csv/.md (default batch6)")
    parser.add_argument("--fields", default=None,
                        help="Follow-up batch: probe exactly these comma-separated built fields")
    parser.add_argument("--prefix", default="F", help="Probe id prefix (default F; use another for a follow-up)")
    parser.add_argument("--supersedes", default=None,
                        help="Comma-separated probe ids this batch replaces when scored together with theirs")
    parser.add_argument("--force", action="store_true",
                        help="Rewrite an existing batch (its BRAIN results would no longer match its expressions)")


def _configure_fields_score(parser) -> None:
    parser.add_argument("--batch", action="append", default=None,
                        help="Manifest batch to score; repeat to score several together (default batch6)")
    parser.add_argument("--final", action="store_true",
                        help="Fix round over: a family that still fails becomes brain_only")


def _cmd_fields_probes(args) -> int:
    from alphalab.fields.field_map import load_field_map
    from alphalab.fields.validate import probe_manifest, probe_sheet
    from alphalab.sim.calibrate import CALIB_DIR, calibration_dir
    from alphalab.utils.private import refuse_inside_git

    catalog = CALIB_DIR.parent / "brain_fields" / "usa_d1_top3000_fields.csv"
    folder = calibration_dir()
    out, sheet = folder / f"{args.batch}.csv", folder / f"{args.batch}.md"
    if (out.exists() or (folder / args.batch).exists()) and not args.force:
        print(f"{out} (or its results folder) exists: BRAIN results are matched to a manifest's expressions, so it "
              "is never rewritten; choose another --batch, or --force")
        return 1
    if args.fields and args.prefix == "F":
        print("a follow-up batch (--fields) needs its own --prefix (F is batch 6's): ids must not collide")
        return 1
    refuse_inside_git([folder, out, sheet], "the field probe batch",
                      ". Set ALPHALAB_CALIB_DIR to a private folder outside the checkout.")
    only = [f.strip() for f in args.fields.split(",") if f.strip()] if args.fields else None
    manifest = probe_manifest(load_field_map(), catalog, per_family=args.per_family, only=only, prefix=args.prefix,
                              supersedes=args.supersedes)
    folder.mkdir(parents=True, exist_ok=True)
    manifest.write_csv(out)
    sheet.write_text(probe_sheet(manifest, args.batch, manifest_path=out), encoding="utf-8", newline="\n")
    print(f"{manifest.height} probes over {manifest['field'].n_unique()} fields -> {out}")
    return 0


def _cmd_fields_score(args) -> int:
    from datetime import date

    import polars as pl

    from alphalab.fields.field_map import FIELD_MAP_PATH
    from alphalab.fields.validate import combine_manifests, score_batch
    from alphalab.sim.calibrate import _fit, calibration_dir, load_brain
    from alphalab.sim.settings import Conventions
    from alphalab.sim.store import FeatureStore

    batches = tuple(getattr(args, "batch", None) or ["batch6"])
    folder = calibration_dir()
    manifests = []
    for name in batches:
        path = folder / f"{name}.csv"
        if not path.exists():
            print(f"{path} not found: run `alab fields probes` and simulate the batch on BRAIN first")
            return 1
        manifests.append(pl.read_csv(path))
    manifest = combine_manifests(manifests)
    conv, store = Conventions.load(), FeatureStore.from_env()
    dropped: list[str] = []
    # the trading calendar, so a market holiday is not a missing session for the post-gap check
    loaded = load_brain(folder, store.sessions(date.min, date.max), batches=batches, strict=False,
                        dropped=dropped)
    ids = set(manifest["id"])
    brain = {k: v for k, v in loaded.items() if k in ids}
    report = folder / (f"{batches[0]}_scores.csv" if len(batches) == 1 else "fields_scores.csv")
    return score_batch(manifest, brain, lambda b: _fit(b, conv, store), FIELD_MAP_PATH, report,
                       gap_dropped={d for d in dropped if d in ids}, final=bool(getattr(args, "final", False)))


def _pool_cli():
    from alphalab.brain.pool import cli as pool_cli

    return pool_cli


def _configure_pool_add(parser) -> None:
    _pool_cli().configure_add(parser)


def _configure_pool_today(parser) -> None:
    _pool_cli().configure_today(parser)


def _configure_pool_show(parser) -> None:
    _pool_cli().configure_show(parser)


def _configure_pool_record(parser) -> None:
    _pool_cli().configure_record(parser)


def _cmd_pool_add(args) -> int:
    return _pool_cli().cmd_add(args)


def _cmd_pool_today(args) -> int:
    return _pool_cli().cmd_today(args)


def _cmd_pool_show(args) -> int:
    return _pool_cli().cmd_show(args)


def _cmd_pool_record(args) -> int:
    return _pool_cli().cmd_record(args)


def _configure_search_run(parser) -> None:
    from alphalab.search import cli as search_cli

    search_cli.configure_run(parser)


def _cmd_search_run(args) -> int:
    from alphalab.search import cli as search_cli

    return search_cli.cmd_run(args)


def _configure_search_report(parser) -> None:
    from alphalab.search import cli as search_cli

    search_cli.configure_report(parser)


def _cmd_search_report(args) -> int:
    from alphalab.search import cli as search_cli

    return search_cli.cmd_report(args)


def _configure_search_nightly(parser) -> None:
    from alphalab.search import nightly

    nightly.configure_nightly(parser)


def _cmd_search_nightly(args) -> int:
    from alphalab.search import nightly

    return nightly.cmd_nightly(args)


def _configure_search_brief(parser) -> None:
    from alphalab.search import nightly

    nightly.configure_brief(parser)


def _cmd_search_brief(args) -> int:
    from alphalab.search import nightly

    return nightly.cmd_brief(args)


def _configure_cache_prune(parser) -> None:
    parser.add_argument("--max-gb", type=float, default=None,
                        help="Cache cap in GB (default ALPHALAB_CACHE_GB or 20)")
    parser.add_argument("--raw", action="store_true", help="Also drop every raw source copy under data/ first")


def _cmd_cache_prune(args) -> int:
    from alphalab.lake.client import LakeClient

    client = LakeClient.from_env()
    if args.raw:
        n, freed = client.evict("data/")
        print(f"raw: evicted {n} file(s), {freed / 1024 ** 3:.1f} GB")
    m, freed, held = client.prune(args.max_gb)
    print(f"pruned {m} file(s), {freed / 1024 ** 3:.1f} GB; {held / 1024 ** 3:.1f} GB held locally")
    return 0


# Subcommand groups. To add `alab <group> <name>`: add a handler above and one entry here:
# {group: {name: (help, handler(args) -> int | None)}} or (help, handler, configure(parser)) to add arguments.
SUBCOMMANDS = {
    "lake": {"verify": ("Check raw data pulls in the lake", _cmd_lake_verify)},
    "cache": {"prune": ("Shrink the local lake mirror (a cache of S3) under the cap", _cmd_cache_prune,
                        _configure_cache_prune)},
    "build": {
        "master": ("Build alphalab security master + calendar", _cmd_build_master),
        "equity-daily": ("Build equity_daily panel (CRSP CIZ + TAQ vwap)", _cmd_build_equity_daily),
        "universe": ("Build TOP3000/2000/1000/500/200 universes", _cmd_build_universe),
        "universe-sp500": ("Build the TOPSP500 universe from CRSP S&P 500 membership", _cmd_build_universe_sp500),
        "features": ("Build BRAIN pv1 wide features", _cmd_build_features, _configure_build_features),
        "fundamentals": ("Build fundamentals_pit (Compustat Snapshot PIT long table)", _cmd_build_fundamentals),
        "estimates": ("Build normalized IBES estimates tables", _cmd_build_estimates, _configure_build_estimates),
    },
    "sim": {
        "calibrate": ("Grid-search simulator conventions against BRAIN", _cmd_sim_calibrate, _configure_sim_calibrate),
        "alpha101": ("Baseline simulation of the 101 Formulaic Alphas", _cmd_sim_alpha101, _configure_sim_alpha101),
    },
    "fields": {
        "probes": ("Write the BRAIN probe batch (batch6.csv/.md) for built fields", _cmd_fields_probes,
                   _configure_fields_probes),
        "score": ("Score probe batches' BRAIN results into field-map statuses", _cmd_fields_score,
                  _configure_fields_score),
    },
    "pool": {
        "add": ("Evaluate an expression BRAIN-style and admit it to the factor pool", _cmd_pool_add,
                _configure_pool_add),
        "today": ("Print today's top pooled alphas for the BRAIN UI; mark them handed_off", _cmd_pool_today,
                  _configure_pool_today),
        "show": ("Show one pool entry", _cmd_pool_show, _configure_pool_show),
        "record": ("Record BRAIN feedback and move the entry's status", _cmd_pool_record, _configure_pool_record),
    },
    "search": {
        "run": ("Run a budgeted alpha search and freeze its shortlist (or resume one)", _cmd_search_run,
                _configure_search_run),
        "report": ("Measure a finished run's shortlist on the holdout and write its private report",
                   _cmd_search_report, _configure_search_report),
        "nightly": ("Run one scheduled date's search and publish its private dated report and status",
                    _cmd_search_nightly, _configure_search_nightly),
        "brief": ("Print the Reporter's input for a date, with expiring signed links", _cmd_search_brief,
                  _configure_search_brief),
    },
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="alab", description="AlphaLab CLI")
    groups = parser.add_subparsers(dest="group", required=True)
    for group, commands in SUBCOMMANDS.items():
        if not commands:
            continue
        gp = groups.add_parser(group)
        cmds = gp.add_subparsers(dest="command", required=True)
        for name, (help_text, handler, *configure) in commands.items():
            cp = cmds.add_parser(name, help=help_text)
            cp.set_defaults(handler=handler)
            for fn in configure:
                fn(cp)
    return parser


def _run_subcommand(argv: list[str]) -> int:
    args = _build_parser().parse_args(argv)
    return args.handler(args) or 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] in SUBCOMMANDS:
        return _run_subcommand(sys.argv[1:])

    parser = argparse.ArgumentParser(
        description="AlphaLab CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Commands
    parser.add_argument(
        "--master", action="store_true",
        help="Build security_master + calendar_master",
    )
    parser.add_argument("--all", action="store_true",
                        help="Master build + download all data")
    parser.add_argument("--ticks", action="store_true",
                        help="Download daily ticks")
    parser.add_argument("--fundamental", action="store_true",
                        help="Download fundamentals")
    parser.add_argument("--top-3000", action="store_true",
                        help="Download top 3000 universe")
    parser.add_argument("--features", action="store_true",
                        help="Build feature wide tables")

    # Options
    parser.add_argument("--start", type=int, default=2017,
                        help="Start year (default: 2017)")
    parser.add_argument("--end", type=int, default=2025,
                        help="End year (default: 2025)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--daily-chunk-size", type=int, default=200)
    parser.add_argument("--daily-sleep-time", type=float, default=0.2)
    parser.add_argument("--max-workers", type=int, default=50)

    args = parser.parse_args()

    import logging
    from alphalab.utils.logger import setup_logger
    logger = setup_logger(
        name="alab",
        log_dir=Path("data/logs"),
        level=logging.INFO,
        console_output=True,
    )

    today = dt.date.today()
    if args.end > today.year:
        parser.error(f"--end {args.end} cannot exceed current year {today.year}")

    has_download = (args.all or args.ticks or args.fundamental
                    or args.top_3000 or args.features)

    if not args.master and not has_download:
        parser.print_help()
        return

    # --all includes --master
    if args.master or args.all:
        _build_master(logger)

    if has_download:
        _download(args, logger)


if __name__ == "__main__":
    sys.exit(main())
