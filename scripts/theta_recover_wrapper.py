#!/usr/bin/env python3
"""Host-side login guard for one theta_recover_day attempt (ENG-93; server only; stdlib only).

The same guard as theta_wrapper.py (`datalake/bin/thetadata-guarded`: flock ~/.cache/thetadata.lock, foreign client
and timer checks, preemption by high-priority waiters), around theta_recover_day.py in its own container
(dl-theta-recover). Low priority: gives the login to scheduled ThetaData jobs and resumes after; it waits for
alpha-lab's theta_universe wrapper the same way (one lock).

One attempt: at most BUDGET (3 h) holding the login, summed over resumes, and nothing after CUTOFF (the ThetaData
subscription ends 2026-12-09). The job gets the end of the remaining budget as THETA_RECOVER_DEADLINE and stops
itself; a timer stops the container 10 min after it as a backstop. Transient failures are retried twice inside the
budget. Never touches tradesk's own jobs, containers or the option recorder's login.

  cd ~/alphalab-theta && setsid nohup python3 theta_recover_wrapper.py --day 2026-12-03 >> recover.log 2>&1 < /dev/null &
  python3 ~/alphalab-theta/theta_recover_wrapper.py --check     # preflight only: no lock, no login
"""
import argparse
import datetime as dt
import importlib.machinery
import importlib.util
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path

HOME = Path.home()
GUARDED = HOME / "apps/tradesk/datalake/bin/thetadata-guarded"
loader = importlib.machinery.SourceFileLoader("thetadata_guarded", str(GUARDED))
spec = importlib.util.spec_from_loader("thetadata_guarded", loader)
tg = importlib.util.module_from_spec(spec)
loader.exec_module(tg)

tg.NAME = "dl-theta-recover"  # Runner / stop_container use this container name
BUDGET = 3 * 3600
MIN_RUN = 600  # less budget than this left: stop instead of logging in again
CUTOFF = dt.datetime(2026, 12, 9, tzinfo=dt.timezone(dt.timedelta(hours=-5)))  # midnight New York (EST)
DONE, PREFLIGHT_FAILED, PREEMPTED, OVER_BUDGET, LOGIN_BUSY = 0, 2, 76, 77, 75
MAX_FAILURES = 3
log = logging.getLogger("theta_recover_wrapper")


def command(day: str, deadline: dt.datetime | None, check: bool) -> list[str]:
    cmd = ["docker", "compose", "--profile", "jobs", "run", "--rm", "-T", "--name", tg.NAME,
           "-e", "DL_THETA_GUARD=external", "-v", f"{HOME}/alphalab-theta:/job:ro"]
    if deadline is not None:
        cmd += ["-e", f"THETA_RECOVER_DEADLINE={deadline.isoformat()}"]
    cmd += ["--entrypoint", "python", "datalake", "/job/theta_recover_day.py", "--day", day]
    return cmd + (["--check"] if check else [])


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def budget_left(used: float) -> float:
    return min(BUDGET - used, (CUTOFF - now()).total_seconds())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2026-12-03")
    ap.add_argument("--check", action="store_true", help="preflight only (no lock, no login)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if a.check:
        return subprocess.run(command(a.day, None, True), cwd=tg.REPO).returncode

    runner = tg.Runner([], preemptible=True, yield_timeout=300)
    used, failures = 0.0, 0
    log.info("recovering %s: login budget %.1f h, cutoff %s", a.day, BUDGET / 3600, CUTOFF.isoformat())
    while True:
        if budget_left(used) < MIN_RUN:
            log.warning("login budget used up (%.0f min held); stopping", used / 60)
            return OVER_BUDGET
        try:
            wait = max(60.0, (CUTOFF - now()).total_seconds() - MIN_RUN)
            with tg.guard.guarded(wait=wait, horizon=600, priority="low", what="alphalab theta_recover_day"):
                left = budget_left(used)
                if left < MIN_RUN:
                    log.warning("login budget used up while waiting; stopping")
                    return OVER_BUDGET
                deadline = now() + dt.timedelta(seconds=left)
                runner.cmd = command(a.day, deadline, False)
                backstop = threading.Timer(left + 600, tg.stop_container)
                backstop.daemon = True
                start = time.monotonic()
                backstop.start()
                try:
                    rc, preempted = runner.run()
                finally:
                    backstop.cancel()
                    used += time.monotonic() - start
        except tg.guard.GuardTimeout as e:
            log.error("%s; no time left before the cutoff", e)
            return LOGIN_BUSY
        log.info("theta_recover_day exited %d after %.0f min holding the login in total", rc, used / 60)
        if runner.stopping or rc in (DONE, PREFLIGHT_FAILED, OVER_BUDGET):
            return rc
        if preempted or rc == PREEMPTED:
            log.info("gave the login way; resuming when it is free again")
            continue
        if budget_left(used) < MIN_RUN:
            log.warning("login budget used up; stopping")
            return OVER_BUDGET
        failures += 1
        log.error("theta_recover_day failed (failure %d/%d)", failures, MAX_FAILURES)
        if failures >= MAX_FAILURES:
            return rc
        time.sleep(300)


if __name__ == "__main__":
    sys.exit(main())
