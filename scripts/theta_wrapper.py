#!/usr/bin/env python3
"""Host-side login guard for alpha-lab's theta_universe pull (server only; stdlib only).

Reuses the tradingview data lake's guard (`datalake/bin/thetadata-guarded`: flock ~/.cache/thetadata.lock, foreign
client / timer checks, preemption by high-priority waiters) with alpha-lab's own container command. Low priority:
gives the login to scheduled ThetaData jobs (SIGUSR1 -> exit 76 after the unit in progress) and resumes after.
Loops until theta_universe reports all units done (exit 0) or fails.
"""
import importlib.machinery
import importlib.util
import logging
import os
import sys
import time
from pathlib import Path

HOME = Path.home()
GUARDED = HOME / "apps/tradingview/datalake/bin/thetadata-guarded"
loader = importlib.machinery.SourceFileLoader("thetadata_guarded", str(GUARDED))
spec = importlib.util.spec_from_loader("thetadata_guarded", loader)
tg = importlib.util.module_from_spec(spec)
loader.exec_module(tg)

tg.NAME = "dl-theta-universe"  # Runner / stop_container use this container name
CMD = ["docker", "compose", "--profile", "jobs", "run", "--rm", "-T", "--name", tg.NAME,
       "-e", "DL_THETA_GUARD=external", "-v", f"{HOME}/alphalab-theta:/job:ro",
       "--entrypoint", "python", "datalake", "/job/theta_universe.py"]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    log = logging.getLogger("theta_wrapper")
    runner = tg.Runner(CMD, preemptible=True, yield_timeout=300)
    failures = 0
    while True:
        try:
            with tg.guard.guarded(wait=12 * 3600, horizon=600, priority="low", what="alphalab theta_universe"):
                rc, preempted = runner.run()
        except tg.guard.GuardTimeout as e:
            log.warning("%s", e)
            continue
        if runner.stopping:
            return rc
        if preempted or rc == tg.PREEMPTED:
            log.info("gave the login way (exit %d); resuming when it is free again", rc)
            continue
        if rc == 0:
            if time.strftime("%Y-%m-%d") < "2026-12-09":  # subscription still live: pick up new sessions
                log.info("theta_universe: all units done so far; checking again in 6 h")
                time.sleep(6 * 3600)
                continue
            log.info("theta_universe: all units done")
            return 0
        failures += 1
        log.error("theta_universe exited %d (failure %d/5)", rc, failures)
        if failures >= 5:
            return rc
        time.sleep(300)


if __name__ == "__main__":
    sys.exit(main())
