"""``alab pool`` commands: add, today, show, record. Every command takes ``--pool-root`` (default: the lake mirror)."""
from __future__ import annotations

import argparse
import json
import sys

from alphalab.brain.pool.registry import Pool, PoolStateError

_STATUSES = ("brain_checked", "submitted", "rejected")


def _out(text: str = "") -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(text)


def _pool(args) -> Pool:
    return Pool(args.pool_root) if args.pool_root else Pool()


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pool-root", help="Pool directory (default: <lake mirror>/alphalab/pool)")


def configure_add(p) -> None:
    _common(p)
    p.add_argument("--expr", required=True, help="BRAIN FASTEXPR expression")
    p.add_argument("--settings", help="BRAIN settings JSON (missing keys take SimSettings defaults)")
    p.add_argument("--rationale", required=True)
    p.add_argument("--card-id")
    p.add_argument("--trial-count", type=int, default=1)


def configure_today(p) -> None:
    _common(p)
    p.add_argument("--n", type=int, default=5)


def configure_show(p) -> None:
    _common(p)
    p.add_argument("pool_id")


def configure_record(p) -> None:
    _common(p)
    p.add_argument("pool_id")
    p.add_argument("--brain-alpha-id")
    p.add_argument("--sharpe", type=float)
    p.add_argument("--fitness", type=float)
    p.add_argument("--turnover", type=float)
    p.add_argument("--prod-corr", choices=["pass", "fail"])
    p.add_argument("--status", required=True, choices=_STATUSES)


def cmd_add(args) -> int:
    from alphalab.brain.pool.export import evaluate_and_add
    from alphalab.sim.settings import Conventions, SimSettings
    from alphalab.sim.store import FeatureStore

    from alphalab.dsl import AlphaParseError
    from alphalab.dsl.validation import AlphaError

    pool = _pool(args)
    try:
        settings = SimSettings.from_brain(json.loads(args.settings)) if args.settings else SimSettings()
        pid, report, _ = evaluate_and_add(args.expr, settings, args.rationale, FeatureStore.from_env(),
                                          Conventions.load(), pool, card_id=args.card_id,
                                          trial_count=args.trial_count)
    except (json.JSONDecodeError, ValueError, KeyError, TypeError, AlphaParseError, AlphaError) as ex:
        _out(f"error: {ex}")
        return 1
    _out(pid)
    for ln in report.lines:
        _out(f"[{'PASS' if ln.passed else 'FAIL'}] {ln.name}: {ln.message}")
    _out(f"Checks: {'PASS' if report.passed else 'FAIL'}" + (f" ({report.status})" if report.status else ""))
    _out(f"Status: {pool.get(pid).status}")
    return 0


def cmd_today(args) -> int:
    from alphalab.brain.pool.export import SEPARATOR, format_entry, max_corr_to_submitted, today

    pool = _pool(args)
    entries = today(pool, args.n)
    if not entries:
        _out("No pooled alphas.")
        return 0
    _out(f"\n{SEPARATOR}\n".join(format_entry(e, max_corr_to_submitted(pool, e)) for e in entries))
    for e in entries:
        pool.set_status(e.pool_id, "handed_off")
    return 0


def cmd_show(args) -> int:
    from alphalab.brain.pool.export import format_entry, max_corr_to_submitted

    pool = _pool(args)
    try:
        e = pool.get(args.pool_id)
    except KeyError:
        _out(f"error: unknown pool_id {args.pool_id}")
        return 1
    _out(format_entry(e, max_corr_to_submitted(pool, e)))
    _out(f"Status: {e.status}  Trials: {e.trial_count}  Card: {e.card_id or '-'}  Created: {e.created_at}")
    _out(f"Fields: {', '.join(e.fields)}")
    for ln in e.checks.lines:
        _out(f"[{'PASS' if ln.passed else 'FAIL'}] {ln.name}: {ln.message}")
    if e.checks.status:
        _out(f"Check status: {e.checks.status}")
    if e.feedback:
        _out(f"BRAIN feedback: {json.dumps(e.feedback, sort_keys=True)}")
    return 0


def _path(cur: str, target: str) -> list[str] | None:
    """Status steps from ``cur`` to ``target`` (auto-passing through brain_checked); None when impossible."""
    if cur == "rejected":
        return None
    if target == "rejected":
        return ["rejected"]
    if target == cur:
        return []
    paths = {("handed_off", "brain_checked"): ["brain_checked"],
             ("handed_off", "submitted"): ["brain_checked", "submitted"],
             ("brain_checked", "submitted"): ["submitted"]}
    return paths.get((cur, target))


def cmd_record(args) -> int:
    pool = _pool(args)
    try:
        cur = pool.get(args.pool_id).status
    except KeyError:
        _out(f"error: unknown pool_id {args.pool_id}")
        return 1
    steps = _path(cur, args.status)
    if steps is None:
        _out(f"error: {args.pool_id}: cannot move {cur} -> {args.status}")
        return 1
    prod = None if args.prod_corr is None else args.prod_corr == "pass"
    pool.record_feedback(args.pool_id, args.brain_alpha_id, args.sharpe, args.fitness, args.turnover, None, prod,
                         "manual")
    try:
        for s in steps:
            pool.set_status(args.pool_id, s)
    except PoolStateError as ex:
        _out(f"error: {ex}")
        return 1
    _out(f"{args.pool_id}: {pool.get(args.pool_id).status}")
    return 0
