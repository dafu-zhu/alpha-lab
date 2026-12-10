"""``alab search run``: one budgeted alpha search on the historical snapshot (``alphalab.search.run``).

A new run needs a snapshot id, hypotheses (a PRIVATE local file of cards, or the seed ideas with a PRIVATE local
binding of their inputs to field ids) and explicit budgets: ``--budget`` (trials the run may charge) and
``--trial-cap`` (trials per hypothesis, at most 24). The crowding prior reads the BRAIN field catalog export
(``--catalog``, default ``configs/brain_fields/usa_d1_top3000_fields.csv`` when present) and the factor pool's BRAIN
feedback (``--pool-root``, default the lake mirror's pool; ``--no-pool`` screens without it). The run is created with
its plan and screening inputs in one transaction. ``--resume`` reopens a run under the configuration and plan it
recorded, whatever the new-run options say; it needs the same ``--runs-root`` and a pool holding the data the run was
set up with (the printed resume command carries both folders).

Candidates come from the user's subscriptions (``SubscriptionRouter``: Claude Code, then Codex); the user runs any
BRAIN simulation, nothing here calls BRAIN. Exit status: 0 finished (the shortlist is frozen, possibly empty); 1 the
run was refused (bad options, another configuration or plan under the run id, a changed snapshot, other pool data);
3 stopped (no provider answered: resume later); 130 interrupted (Ctrl-C or SIGTERM): once the run and its plan are
saved, the run is checkpointed and marked stopped (the message gives the resume command); before that nothing was
saved (start it again). The message follows what the records hold, not where the interruption came. However the
command ends (refused, stopped, interrupted or failed), a run it opened is left stopped or finished, never running.

A real run loads the TOP3000 snapshot over the selection window (several GB), so it is a server job (CLAUDE.md rule
8: ``systemd-run --user --unit=al-job-search-<run> -p Nice=10 -p MemoryMax=3G --collect ...``), and the provider CLIs
it calls must be signed in where it runs.

``alab search report``: the private report of a finished run (``alphalab.search.report``). It first runs the held-out
step (``holdout.measure``: each frozen shortlist entry on the snapshot's holdout, recorded in the factor pool) for the
entries not measured yet, unless ``--no-measure``; that needs the run's snapshot (``open_snapshot`` with the inputs
the run recorded) and the pool (``--pool-root``, default the lake mirror's), so for a real run it is a server job too
when anything is left to measure. Before anything is read or written, every place the command may write is checked,
links followed, and refused inside a git checkout: the report's files, the pool's places (``Pool.write_paths``) and
the run's records (``run_state.run_paths``). A run measured before must name the pool it was measured into
(``holdout.check_pool``: its identity, and each recorded outcome's alpha under its pool id). A report alone opens the
pool read-only (``Pool(readonly=True)``: it reads a private copy and creates nothing beside the pool). Then it writes
``report.md`` and ``report.json`` to ``--out`` (default: the run's records folder), refused inside a git checkout.
Exit status: 0 written; 1 refused (no such run, a run not finished, a changed snapshot, an output folder or pool in a
git checkout, another pool than the run's or an older copy of it, a pool that kept changing while it was read, a
selection rerun that does not reproduce its frozen screen); 130 interrupted (the held-out outcomes recorded so far
are kept: the same command finishes the report).

PRIVATE: the output lists expressions and field ids; it goes to the terminal only. The report's terminal summary
lists neither.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import shlex
import signal
import sqlite3
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from alphalab.search.generation import (
    MAX_CANDIDATES,
    VariantGrid,
    load_binding,
    load_catalog,
    load_names,
    seed_hypotheses,
)
from alphalab.search.run import (
    DEFAULT_VARIANTS,
    MAX_REVISIONS,
    PLAN,
    SearchOutcome,
    SearchPlan,
    crowding_prior,
    load_alpha_counts,
    prod_corr_feedback,
    run_search,
    saved_plan,
    setup_records,
)
from alphalab.search.run_state import (
    Hypothesis,
    IncompatibleCheckpoint,
    RunConfig,
    RunState,
    RunStateError,
    conventions_key,
)
from alphalab.search.snapshot import SnapshotError
from alphalab.sim.settings import CONFIG_DIR

DEFAULT_CATALOG = CONFIG_DIR / "brain_fields" / "usa_d1_top3000_fields.csv"  # PRIVATE, gitignored
PROVIDERS = ("claude", "codex")
EXIT_REFUSED, EXIT_STOPPED, EXIT_INTERRUPTED = 1, 3, 130


def _out(text: str = "") -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(text, flush=True)


# -- what the command builds on (tests replace these) -------------------------------------------------------------


def open_snapshot(snapshot_id: str, expect: Mapping[str, str] | None = None) -> Any:
    """The checked historical snapshot (``load_snapshot`` on the lake mirror); ``expect``: the inputs a run
    recorded (``SnapshotMismatch`` when they changed)."""
    from alphalab.search.snapshot import load_snapshot

    return load_snapshot(snapshot_id, expect=expect)


def make_router(names: Sequence[str]) -> Any:
    """A ``SubscriptionRouter`` over the named providers, in order."""
    from alphalab.search.providers import ClaudeCli, CodexCli, SubscriptionRouter

    makers = {"claude": ClaudeCli, "codex": CodexCli}
    return SubscriptionRouter([makers[n]() for n in names])


def pool_root(root: Path | None) -> Path:
    """``root``, or the lake mirror's factor pool folder; resolves the path only, opens nothing."""
    if root is not None:
        return Path(root)
    from alphalab.lake.client import LakeClient

    return Path(LakeClient.from_env().local_path("alphalab/pool"))


def known_pool_root(root: Path | None) -> Path | None:
    """``root``, or the lake mirror's factor pool folder when the lake is set up, else ``None`` (no
    ``LOCAL_STORAGE_PATH``): a command that may not need the pool checks the one it knows of before anything else,
    and asks for the lake only once it needs the pool. Any other error finding the pool is raised. Resolves the path
    only, opens nothing."""
    from alphalab.lake.client import LakeNotConfigured

    try:
        return pool_root(root)
    except LakeNotConfigured:
        return None


def check_pool_places(root: Path) -> None:
    """Every place a command may write for the pool at ``root``: the pool's own files and the folder a read-only copy
    of it goes to. ``ValueError`` (links followed) before anything is opened, created or copied."""
    from alphalab.brain.pool.registry import Pool
    from alphalab.utils.private import refuse_inside_git

    refuse_inside_git(Pool.write_paths(root), "the pool")
    Pool.copy_folder(root)


def open_pool(root: Path | None, *, readonly: bool = False) -> Any:
    """The factor pool at ``root`` (default: the lake mirror's); ``readonly``: an existing pool, never written."""
    from alphalab.brain.pool.registry import Pool

    return Pool(pool_root(root), readonly=readonly)


# -- options --------------------------------------------------------------------------------------------------------


def _providers(text: str) -> tuple[str, ...]:
    names = tuple(n.strip() for n in text.split(",") if n.strip())
    bad = [n for n in names if n not in PROVIDERS]
    if not names or bad or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"providers must be distinct names from {', '.join(PROVIDERS)}, got {text!r}")
    return names


def configure_run(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-id", required=True, help="The run's name: 1-128 letters, digits, '.', '_' or '-'")
    p.add_argument("--resume", action="store_true",
                   help="Resume the run with the configuration and plan it recorded (the new-run options are ignored)")
    add_run_options(p)


def add_run_options(p: argparse.ArgumentParser) -> None:
    """The options of ``alab search run`` other than ``--run-id`` and ``--resume``: its folders, providers and the
    new-run options (``alab search nightly`` takes them too)."""
    p.add_argument("--runs-root", type=Path, help="Run records folder (default <lake mirror>/alphalab/search/runs)")
    p.add_argument("--pool-root", type=Path, help="Factor pool folder (default <lake mirror>/alphalab/pool)")
    p.add_argument("--providers", type=_providers, default=PROVIDERS,
                   help="Generation providers in the order they are asked (default claude,codex)")
    new = p.add_argument_group("a new run")
    new.add_argument("--snapshot", help="Snapshot id of the historical snapshot to search")
    cards = new.add_mutually_exclusive_group()
    cards.add_argument("--hypotheses", type=Path, help="PRIVATE local YAML or JSON list of hypothesis cards")
    cards.add_argument("--binding", type=Path,
                       help="PRIVATE local YAML or JSON binding of the seed ideas' inputs to field ids")
    new.add_argument("--budget", type=int, help="Most trials the run may charge (required)")
    new.add_argument("--trial-cap", type=int, help=f"Most trials per hypothesis, 1-{MAX_CANDIDATES} (required)")
    new.add_argument("--revisions", type=int, default=MAX_REVISIONS,
                     help=f"Targeted revisions per hypothesis after a local failure, 0-{MAX_REVISIONS} "
                          f"(default {MAX_REVISIONS})")
    new.add_argument("--variants", type=int, default=DEFAULT_VARIANTS,
                     help=f"Candidates each attempt declares, nearest-first from its base (default {DEFAULT_VARIANTS})")
    new.add_argument("--catalog", type=Path,
                     help="PRIVATE BRAIN field catalog export: field descriptions, and alphaCount for the crowding "
                          "prior (default configs/brain_fields/usa_d1_top3000_fields.csv when present)")
    new.add_argument("--operators", type=Path,
                     help="PRIVATE list of the account's operators (default: every operator the local DSL implements)")
    new.add_argument("--extra-fields", default="",
                     help="Comma-separated snapshot fields every request may also read, e.g. a group field")
    new.add_argument("--no-pool", action="store_true",
                     help="Screen without the factor pool: no correlation check, no crowding feedback")


def _file_ref(path: Path | None) -> dict | None:
    if path is None:
        return None
    return {"name": path.name, "sha1": hashlib.sha1(path.read_bytes()).hexdigest()}


def load_hypotheses(path: Path, trial_cap: int) -> list[Hypothesis]:
    """Hypothesis cards from a YAML or JSON list (or a mapping with a ``hypotheses`` list), each given
    ``trial_cap``; a card that names another cap is refused."""
    text = path.read_text(encoding="utf-8")
    data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if isinstance(data, Mapping):
        data = data.get("hypotheses")
    if not isinstance(data, list) or not data or not all(isinstance(d, Mapping) for d in data):
        raise ValueError(f"{path}: expected a non-empty list of hypothesis cards")
    out = []
    for i, d in enumerate(data):
        if d.get("trial_cap", trial_cap) != trial_cap:
            raise ValueError(f"{path}: card {i + 1} sets trial_cap {d['trial_cap']}; the run's --trial-cap is "
                             f"{trial_cap}")
        try:
            out.append(Hypothesis(**{**d, "trial_cap": trial_cap}))
        except TypeError as e:
            raise ValueError(f"{path}: card {i + 1}: {e}") from None
    return out


def _new_run(args: argparse.Namespace, opened: Callable[[Any], None] | None = None
             ) -> tuple[RunState, SearchPlan, Any, Any]:
    missing = [f"--{n.replace('_', '-')}" for n in ("snapshot", "budget", "trial_cap") if getattr(args, n) is None]
    if not (args.hypotheses or args.binding):
        missing.append("--hypotheses or --binding")
    if missing:
        raise ValueError(f"a new run needs {', '.join(missing)} (or --resume)")
    if not 1 <= args.trial_cap <= MAX_CANDIDATES:
        raise ValueError(f"--trial-cap must be 1 to {MAX_CANDIDATES}, got {args.trial_cap}")
    snapshot = _opened(open_snapshot(args.snapshot), opened)
    available = set(snapshot.fields)
    if args.hypotheses:
        hyps = load_hypotheses(args.hypotheses, args.trial_cap)
    else:
        hyps, skipped = seed_hypotheses(load_binding(args.binding), available, trial_cap=args.trial_cap)
        for idea, lacking in skipped.items():
            _out(f"seed idea {idea} skipped: no snapshot field bound to {', '.join(lacking)}")
        if not hyps:
            raise ValueError("no seed idea has all its inputs bound to snapshot fields")
    extra = tuple(dict.fromkeys(f.strip() for f in args.extra_fields.split(",") if f.strip()))
    for what, names in [*((f"hypothesis {h.hypothesis_id}", h.fields) for h in hyps), ("--extra-fields", extra)]:
        if lacking := sorted(set(names) - available):
            raise ValueError(f"{what} reads fields that are not search fields of snapshot {args.snapshot}: {lacking}")
    catalog = args.catalog if args.catalog is not None else (DEFAULT_CATALOG if DEFAULT_CATALOG.is_file() else None)
    used = list(dict.fromkeys([*(f for h in hyps for f in h.fields), *extra]))
    infos = load_catalog(catalog) if catalog else {}
    counts = load_alpha_counts(catalog) if catalog else {}
    pool = None if args.no_pool else open_pool(args.pool_root)
    feedback = prod_corr_feedback(pool) if pool is not None else []
    failures = [(f["card_id"], f["fields"]) for f in feedback]
    order, prior = crowding_prior(hyps, {f: counts[f] for f in used if f in counts}, failures)
    pool_root = None if pool is None else str(args.pool_root) if args.pool_root is not None else "lake mirror"
    plan = SearchPlan(order=order, revisions=args.revisions, variants=args.variants, grid=VariantGrid(),
                      fields=tuple(infos[f] for f in used if f in infos),
                      operators=tuple(load_names(args.operators)) if args.operators else None, extra_fields=extra,
                      pool=pool is not None, prior=prior,
                      inputs={"catalog": _file_ref(catalog), "operators": _file_ref(args.operators),
                              "alpha_counts": sum(f in counts for f in used), "pool": pool_root,
                              "pool_feedback": [{k: f[k] for k in ("pool_id", "card_id", "recorded_at")}
                                                for f in feedback]})
    config = RunConfig(args.run_id, snapshot.ref(), tuple(hyps), snapshot.settings(), args.budget,
                       conventions_key(snapshot.conventions))
    # the plan and the screening inputs are written with the run's creation: a run never exists without them
    return RunState.open(config, args.runs_root, records=setup_records(plan, pool)), plan, snapshot, pool


def _opened(snapshot: Any, opened: Callable[[Any], None] | None) -> Any:
    """``snapshot``, once ``opened`` (when given) was told of it."""
    if opened is not None:
        opened(snapshot)
    return snapshot


def _resumed_inputs(args: argparse.Namespace, state: RunState, opened: Callable[[Any], None] | None = None
                    ) -> tuple[SearchPlan, Any, Any]:
    """What resuming ``state`` reads: the plan it saved, its snapshot (``SnapshotMismatch`` when the inputs it
    recorded changed) and, when the plan uses one, the pool."""
    plan = saved_plan(state)
    if state.status == "finished":  # nothing left to read: the frozen shortlist is in the records
        return plan, None, open_pool(args.pool_root) if plan.pool else None
    snap = state.config.snapshot
    snapshot = _opened(open_snapshot(snap.snapshot_id, expect=dict(snap.inputs)), opened)
    return plan, snapshot, open_pool(args.pool_root) if plan.pool else None


@contextlib.contextmanager
def _sigterm_as_interrupt() -> Iterator[None]:
    """SIGTERM (systemd stopping the job) raises ``KeyboardInterrupt``, so the run is checkpointed as stopped."""
    def handler(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt(f"signal {signum}")

    try:
        old = signal.signal(signal.SIGTERM, handler)
    except (ValueError, OSError, AttributeError):  # not the main thread, or no SIGTERM here
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, old)


# -- output -----------------------------------------------------------------------------------------------------------


def _counts(d: Mapping[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(d.items())) or "none"


def print_report(outcome: SearchOutcome) -> None:
    r = outcome.report
    _out(f"run {r['run_id']} (snapshot {r['snapshot_id']}, selection {r['selection_window'][0]} to "
         f"{r['selection_window'][1]}): {outcome.status}; {r['spent']} of {r['budget']} trials charged "
         f"({_counts(r['trials'])})")
    _out("hypotheses, in budget order:")
    for hid in r["order"]:
        h = r["hypotheses"][hid]
        line = (f"  {hid}: {h['outcome']}; {h['attempts']} attempt(s), {h['refused']} refused; {h['charged']} of "
                f"{h['cap']} trials; {h['eligible']} eligible")
        firsts = h["detail"][-1].get("first_failures") if h["detail"] else None
        if h["outcome"] != "qualified" and firsts:
            line += f"; last first failures: {_counts(firsts)}"
        _out(line)
    for name, outcomes in sorted(r["providers"].items()):
        _out(f"provider {name}: {_counts(outcomes)}")
    if outcome.status != "finished":
        return
    if r["empty"]:
        _out(f"shortlist (frozen): empty. {r['reason'][0].upper()}{r['reason'][1:]}.")
        return
    _out(f"shortlist (frozen): {len(r['selected'])} candidate(s), best first")
    for s in r["selected"]:
        m, st = s["metrics"], s["settings"]
        _out(f"  {s['rank']}. {s['hypothesis_id']} attempt {s['attempt']} variant {s['variant']} [{s['provider']}]: "
             f"score {s['score']:.3f}, Sharpe {m['sharpe']:.2f}, fitness {m['fitness']:.2f}, turnover "
             f"{m['turnover']:.1%}; {s['eligible_variants']} eligible variant(s)")
        _out(f"     {s['expression']}")
        _out(f"     decay {st['decay']}, neutralization {st['neutralization']}, truncation {st['truncation']}, "
             f"universe {st['universe']}, delay {st['delay']}")
        _out(f"     source: {s['attribution']}")


# -- the command -------------------------------------------------------------------------------------------------------


def resume_command(args: argparse.Namespace) -> str:
    """The command that resumes the run of ``args``: its folders and providers included."""
    parts = ["alab", "search", "run", "--run-id", args.run_id, "--resume"]
    if args.runs_root is not None:
        parts += ["--runs-root", str(args.runs_root)]
    if args.pool_root is not None:
        parts += ["--pool-root", str(args.pool_root)]
    if tuple(args.providers) != PROVIDERS:
        parts += ["--providers", ",".join(args.providers)]
    return " ".join(shlex.quote(p) for p in parts)


def _saved_run(args: argparse.Namespace) -> RunState | None:
    """The run of ``args`` as its records hold it, when its setup committed (the run and its plan); else None."""
    try:
        state = RunState.resume(args.run_id, args.runs_root)
    except (FileNotFoundError, RunStateError, ValueError, OSError, sqlite3.Error):
        return None
    return state if state.record(PLAN) is not None else None


def _interrupted(args: argparse.Namespace, state: RunState | None, resume: str) -> int:
    """Report an interruption by what the records hold: once the run's setup committed it is a checkpoint (marked
    stopped unless finished; the resume command follows), before that nothing was saved (start it again)."""
    state = state if state is not None else _saved_run(args)
    if state is None:
        _out(f"interrupted while setting up run {args.run_id}: nothing was saved. Start it again with the same "
             f"options.")
        return EXIT_INTERRUPTED
    state.stop()  # a no-op on a finished run
    _out(f"interrupted: run {args.run_id} is checkpointed ({state.spent} of {state.config.budget} trials charged; "
         f"{state.status}); resume with: {resume}")
    return EXIT_INTERRUPTED


def configure_report(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-id", required=True, help="The finished run to report on")
    p.add_argument("--runs-root", type=Path, help="Run records folder (default <lake mirror>/alphalab/search/runs)")
    p.add_argument("--pool-root", type=Path, help="Factor pool folder (default <lake mirror>/alphalab/pool)")
    p.add_argument("--out", type=Path,
                   help="PRIVATE folder for report.md and report.json (default: the run's records folder); refused "
                        "inside a git checkout")
    p.add_argument("--no-measure", action="store_true",
                   help="Report what is recorded; leave shortlist entries without a held-out result unmeasured")


def cmd_run(args: argparse.Namespace, *, opened: Callable[[Any], None] | None = None) -> int:
    """``alab search run``. ``opened``: called with the snapshot once the command has opened it (a caller records
    what the run reads, as ``alab search nightly`` does its date)."""
    resume = resume_command(args)
    with _sigterm_as_interrupt():  # from the start: an interruption is reported by what the records hold
        state = None  # the run once this command opened it (opening marks it running)
        try:
            try:
                if args.resume:
                    state = RunState.resume(args.run_id, args.runs_root)
                    plan, snapshot, pool = _resumed_inputs(args, state, opened)
                else:
                    state, plan, snapshot, pool = _new_run(args, opened)
            except (ValueError, KeyError, FileNotFoundError, RunStateError, SnapshotError, yaml.YAMLError) as e:
                _out(f"refused: {e}")
                return EXIT_REFUSED
            try:
                outcome = run_search(state, snapshot, make_router(args.providers), plan, pool=pool,
                                     progress=lambda line: _out(f"  {line}"))
            except (IncompatibleCheckpoint, ValueError) as e:
                _out(f"refused: {e}")
                return EXIT_REFUSED
        except KeyboardInterrupt:
            return _interrupted(args, state, resume)
        finally:  # however the command ends (refused, failed, interrupted), a run it opened is not left running
            if state is not None:
                with contextlib.suppress(Exception):  # never hide why it ended
                    state.stop()  # a no-op once the run is finished
    print_report(outcome)
    if outcome.status != "finished":
        when = f" (a provider is expected back at {outcome.reopens_at.isoformat()})" if outcome.reopens_at else ""
        _out(f"stopped: {outcome.reason}{when}. Resume with: {resume}")
        return EXIT_STOPPED
    return 0


def cmd_report(args: argparse.Namespace, *, opened: Callable[[Any], None] | None = None) -> int:
    """``alab search report``. ``opened``: as for ``cmd_run`` (the snapshot is opened only to measure)."""
    from alphalab.brain.pool.registry import PoolBusy
    from alphalab.search import report
    from alphalab.search.holdout import check_pool, freeze, measure

    with _sigterm_as_interrupt():
        try:
            # every place the command may write is checked before anything is read or written: the report's files,
            # the pool's places and its read-only copy's folder, then the run's records (``recorded_status`` checks
            # them before opening ``run.db``). Reopening the run below may upgrade an older ``run.db``.
            run_dir = RunState.folder(args.run_id, args.runs_root)
            out = report.private_folder(args.out if args.out is not None else run_dir)
            root = known_pool_root(args.pool_root)  # None: no lake set up, so opening the pool below refuses
            if root is not None:
                check_pool_places(root)
            # read without reopening: reopening a run that is not finished would mark it running
            status = RunState.recorded_status(args.run_id, args.runs_root)
            if status != "finished":
                raise RunStateError(f"run {args.run_id} is {status}; finish it first with alab search run --run-id "
                                    f"{args.run_id} --resume")
            state = RunState.resume(args.run_id, args.runs_root)
            frozen = freeze(state)  # the shortlist the search froze (a run closed without one freezes it now)
            missing = [k for k in frozen.keys if k not in state.holdout()]
            measuring = bool(missing) and not args.no_measure
            pool = None
            if measuring or state.holdout():
                if state.holdout_binding() is not None:  # measured before: only into the pool it was bound to
                    check_pool(state, open_pool(root, readonly=True))
                pool = open_pool(root, readonly=not measuring)  # a report alone never writes to the pool
            if measuring:
                snap = state.config.snapshot
                snapshot = _opened(open_snapshot(snap.snapshot_id, expect=dict(snap.inputs)), opened)
                _out(f"measuring {len(missing)} shortlist entr{'y' if len(missing) == 1 else 'ies'} on the holdout")
                measure(state, snapshot, pool)
            rec = report.build(state, pool)
            md, js = report.write(out, rec)
        except KeyboardInterrupt:
            _out(f"interrupted: the held-out outcomes recorded so far are kept and none is measured twice; run the "
                 f"same command again to finish the report of run {args.run_id}")
            return EXIT_INTERRUPTED
        except (ValueError, KeyError, FileNotFoundError, RunStateError, SnapshotError, PoolBusy) as e:
            _out(f"refused: {e}")
            return EXIT_REFUSED
    for line in report.summary_lines(rec):
        _out(line)
    _out(f"report written (PRIVATE): {md} and {js.name}")
    return 0
