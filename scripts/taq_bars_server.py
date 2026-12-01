"""TAQ millisecond trades -> 1-minute bars for every session 2010-01 .. latest, aggregated inside WRDS PostgreSQL and
written straight to the lake (runs on the Hetzner server in the datalake image; WRDS grid was not scheduling jobs on
2026-12-01, so this replaces scripts/wrds_cloud/taq_bars.py).

User-approved 2026-12-01 (TAQ before WRDS ends 2026-12-09). Raw, vendor-shaped (normalized into alpha-lab's schema
later; TAQ symbol -> PERMNO via wrdsapps_link_crsp_taqm.taqmclink):
  s3://qr-data-2026/data/equity/taq/bars_1m/date=YYYY-MM-DD/bars.parquet
  s3://qr-data-2026/data/equity/taq/bars_1m/_manifests/date=YYYY-MM-DD.json
Bar definition: trades with tr_corr = '00', price > 0, size > 0; symbols with no suffix or a one-letter class suffix
A-D; every minute 04:00-20:00 ET with a trade; mod = minute of day (ET); o/c = first/last trade by (time_m,
tr_seqnum); dv = sum(price*size). Columns: date, sym_root, sym_suffix, mod, n, vol, dv, lo, hi, o, c, available_at
(session date 20:30 ET, UTC), captured_at_utc.

Order: 2010-2015 first (TAQ is the only minute source there; Alpaca minute bars start 2016), then 2026 back to 2016.
Resumable: days with a manifest are skipped. WORKERS parallel connections.

  docker compose --profile jobs run --rm -T --name dl-taq-bars -v ~/alphalab-wrds:/job:ro --entrypoint python \
      datalake /job/taq_bars_server.py
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import io
import logging
import os
import sys
import threading
import time

sys.path.insert(0, os.getcwd())

import pyarrow as pa  # noqa: E402
import pyarrow.csv as pcsv  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from dl import common as c  # noqa: E402
from dl.jobs import wrds_archive as wa  # noqa: E402

log = logging.getLogger("taq_bars")
ROOT = "data/equity/taq/bars_1m"
WORKERS = int(os.environ.get("TAQ_WORKERS", "6"))
YEARS = range(2010, 2027)

SQL = """COPY (
SELECT sym_root, sym_suffix,
  (extract(hour from time_m) * 60 + extract(minute from time_m))::int2 AS mod,
  count(*)::int4 AS n, sum(size)::int8 AS vol, sum(price * size)::float8 AS dv,
  min(price)::float8 AS lo, max(price)::float8 AS hi,
  (array_agg(price ORDER BY time_m, tr_seqnum))[1]::float8 AS o,
  (array_agg(price ORDER BY time_m DESC, tr_seqnum DESC))[1]::float8 AS c
FROM {schema}.{table}
WHERE tr_corr = '00' AND price > 0 AND size > 0 AND (sym_suffix IS NULL OR sym_suffix ~ '^[A-D]$')
GROUP BY 1, 2, 3
) TO STDOUT WITH (FORMAT csv, HEADER true)"""
TYPES = {"sym_root": pa.string(), "sym_suffix": pa.string(), "mod": pa.int16(), "n": pa.int32(), "vol": pa.int64(),
         "dv": pa.float64(), "lo": pa.float64(), "hi": pa.float64(), "o": pa.float64(), "c": pa.float64()}

_local = threading.local()


def connect_retry():
    """WRDS caps connections per user ('too many connections for role'): wait for a free slot instead of failing."""
    for attempt in range(60):
        try:
            return wa.connect()
        except Exception as e:  # noqa: BLE001
            if "too many connections" not in str(e):
                raise
            if attempt % 10 == 0:
                log.warning("WRDS connection limit reached: waiting for a free slot (attempt %d)", attempt + 1)
            time.sleep(30)
    raise RuntimeError("no WRDS connection slot after 30 min")


def conn():
    con = getattr(_local, "con", None)
    if con is None or con.closed:
        con = connect_retry()
        con.autocommit = True
        _local.con = con
    return con


def sessions() -> list[tuple[dt.date, str, str]]:
    con = connect_retry()
    cur = con.cursor()
    cur.execute("SELECT n.nspname, c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = ANY(%s) AND c.relname ~ '^ctm_[0-9]{8}$'", ([f"taqm_{y}" for y in YEARS],))
    out = []
    for schema, table in cur.fetchall():
        d = dt.date(int(table[4:8]), int(table[8:10]), int(table[10:12]))
        if schema == f"taqm_{d.year}":
            out.append((d, schema, table))
    con.close()
    early = sorted(x for x in out if x[0].year <= 2015)
    late = sorted((x for x in out if x[0].year >= 2016), reverse=True)
    return early + late


def one_day(d: dt.date, schema: str, table: str) -> tuple[dt.date, int, float]:
    t0 = time.monotonic()
    for attempt in range(3):
        try:
            buf = io.BytesIO()
            conn().cursor().copy_expert(SQL.format(schema=schema, table=table), buf)
            break
        except Exception as e:  # noqa: BLE001 - retried; a lost connection is reopened
            log.warning("%s attempt %d: %s", d, attempt + 1, str(e).splitlines()[0][:200])
            try:
                conn().close()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(60 * (attempt + 1))
    else:
        raise RuntimeError(f"{d}: failed after 3 attempts")
    buf.seek(0)
    t = pcsv.read_csv(buf, convert_options=pcsv.ConvertOptions(column_types=TYPES, strings_can_be_null=True))
    n = t.num_rows
    avail = dt.datetime.combine(d, dt.time(20, 30), c.NY).astimezone(dt.timezone.utc)
    t = t.append_column("date", pa.array([d] * n, pa.date32()))
    t = t.append_column("available_at", pa.array([avail] * n, pa.timestamp("us", tz="UTC")))
    t = t.append_column("captured_at_utc", pa.array([c.now_utc()] * n, pa.timestamp("us", tz="UTC")))
    out = io.BytesIO()
    pq.write_table(t, out, compression="zstd")
    c.put_bytes(f"{ROOT}/date={d}/bars.parquet", out.getvalue())
    c.put_json(f"{ROOT}/_manifests/date={d}.json",
               {"date": str(d), "rows": n, "source": f"WRDS PostgreSQL {schema}.{table} (TAQ millisecond trades)",
                "bytes": out.tell(), "seconds": round(time.monotonic() - t0, 1), "completed_at": c.now_utc().isoformat()})
    return d, n, time.monotonic() - t0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("botocore").setLevel(logging.WARNING)
    todo = sessions()
    done = {k["Key"].rsplit("date=", 1)[1][:10] for k in c.list_keys(f"{ROOT}/_manifests/")}
    todo = [x for x in todo if str(x[0]) not in done]
    log.info("%d sessions to build (%d already done), %d workers", len(todo), len(done), WORKERS)
    failed, t0, n_done = [], time.monotonic(), 0
    with cf.ThreadPoolExecutor(WORKERS) as p:
        futs = {p.submit(one_day, *x): x[0] for x in todo}
        for f in cf.as_completed(futs):
            try:
                d, n, secs = f.result()
                n_done += 1
                if n_done <= 5 or n_done % 25 == 0:
                    rate = n_done / max(time.monotonic() - t0, 1) * 3600
                    log.info("%s: %s bars, %.0f s | %d/%d done, %.0f sessions/h", d, f"{n:,}", secs, n_done,
                             len(todo), rate)
            except Exception as e:  # noqa: BLE001
                failed.append(str(futs[f]))
                log.error("%s failed: %s", futs[f], str(e)[:200])
    log.info("done: %d sessions, %d failed %s", n_done, len(failed), failed[:20])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
