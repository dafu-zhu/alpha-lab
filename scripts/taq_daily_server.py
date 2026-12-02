"""Aggregate TAQ 1-minute bars (lake) to daily per-symbol stats, ON THE SERVER, so only small yearly files need to be
downloaded. Runs in the datalake image; alpha-lab's src/ is mounted read-only at /alab.

  s3://qr-data-2026/data/equity/taq/bars_1m/date=D/bars.parquet               (input, read-only)
  s3://qr-data-2026/alphalab/staging/taq_daily/year=YYYY.parquet              (output)
  s3://qr-data-2026/alphalab/staging/taq_daily/_manifests/year=YYYY.json      (dates, rows, built_at, source prefix)

For each year 2010..2026 the year is (re)built whenever its set of TAQ session dates differs from the `dates` recorded
in the output manifest (missing manifest = differs), because the TAQ bar pull may still be filling years. One day in
memory at a time; only the small per-day aggregates are accumulated.

Run from the tradingview compose dir, like taq_bars_server.py:
  docker compose --profile jobs run --rm -T --name alab-taq-daily -v ~/alphalab-src/src:/alab:ro \
      -v ~/alphalab-wrds:/job:ro --entrypoint nice datalake python /job/taq_daily_server.py
"""

from __future__ import annotations

import datetime as dt
import io
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/alab")

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from alphalab.build.taq_daily import aggregate_day, years_to_build  # noqa: E402
from dl import common as c  # noqa: E402

log = logging.getLogger("taq_daily")
SRC = "data/equity/taq/bars_1m"
OUT = "alphalab/staging/taq_daily"
YEARS = range(2010, 2027)


def taq_dates() -> dict[int, set[dt.date]]:
    """Session dates that have a TAQ manifest (i.e. a completed bars.parquet), by year."""
    out: dict[int, set[dt.date]] = {y: set() for y in YEARS}
    for k in c.list_keys(f"{SRC}/_manifests/"):
        d = dt.date.fromisoformat(k["Key"].rsplit("date=", 1)[1][:10])
        if d.year in out:
            out[d.year].add(d)
    return out


def recorded_dates() -> dict[int, set[dt.date]]:
    out: dict[int, set[dt.date]] = {}
    for y in YEARS:
        raw = c.get_bytes(f"{OUT}/_manifests/year={y}.json")
        if raw is not None:
            out[y] = {dt.date.fromisoformat(s) for s in json.loads(raw)["dates"]}
    return out


def get_bytes_retry(key: str, attempts: int = 4) -> bytes | None:
    """c.get_bytes with retries: the object store occasionally drops a response stream mid-read (IncompleteRead)."""
    for i in range(attempts):
        try:
            return c.get_bytes(key)
        except Exception as e:  # noqa: BLE001
            if i == attempts - 1:
                raise
            log.warning("%s: read failed (%s), retry %d/%d", key, str(e)[:120], i + 1, attempts - 1)
            time.sleep(10 * (i + 1))
    raise AssertionError("unreachable")


def build_year(year: int, dates: set[dt.date]) -> int:
    t0 = time.monotonic()
    parts = []
    for d in sorted(dates):
        raw = get_bytes_retry(f"{SRC}/date={d}/bars.parquet")
        if raw is None:
            raise RuntimeError(f"{d}: manifest exists but bars.parquet is missing")
        parts.append(aggregate_day(pq.read_table(io.BytesIO(raw))))
        del raw
    t = pa.concat_tables(parts)
    buf = io.BytesIO()
    pq.write_table(t, buf, compression="zstd")
    c.put_bytes(f"{OUT}/year={year}.parquet", buf.getvalue())
    c.put_json(f"{OUT}/_manifests/year={year}.json",
               {"year": year, "dates": [str(d) for d in sorted(dates)], "rows": t.num_rows, "bytes": buf.tell(),
                "source": f"s3://{SRC}/", "built_at": c.now_utc().isoformat(),
                "seconds": round(time.monotonic() - t0, 1)})
    log.info("year=%d: %d sessions, %s rows, %.0f s", year, len(dates), f"{t.num_rows:,}", time.monotonic() - t0)
    return t.num_rows


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("botocore").setLevel(logging.WARNING)
    by_year = taq_dates()
    todo = years_to_build(by_year, recorded_dates())
    log.info("%d years to build: %s", len(todo), todo)
    failed = []
    for y in todo:
        try:
            build_year(y, by_year[y])
        except Exception as e:  # noqa: BLE001
            failed.append(y)
            log.error("year=%d failed: %s", y, str(e)[:200])
    log.info("done: %d built, %d failed %s", len(todo) - len(failed), len(failed), failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
