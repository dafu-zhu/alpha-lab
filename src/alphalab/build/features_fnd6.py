"""BRAIN fundamental6 fields as wide date x sec_id matrices, built from ``alphalab/fundamentals_pit/``.

Layout is pv1's: ``alphalab/features/<field>/year=YYYY.parquet`` (+ ``.meta.json``), column ``date`` (every
calendar session of the year) then one Float64 column per security, named ``str(sec_id)``, ascending.

Rules
-----
* On session d, a field's value comes from the most recent ``datadate`` among the fundamentals_pit rows valid on d
  (``valid_from <= d <= valid_to``, null ``valid_to`` = open). A restatement therefore takes over on its own
  ``valid_from``; a value carries forward until a newer period or version becomes valid.
* Null more than ``STALE_DAYS`` (450) calendar days after the shown ``datadate``: a company that stops filing leaves.
* Expression fields (``compustat_expr``) combine items on ONE period: the latest ``datadate`` over all the
  expression's items valid on d; an item with no row for that period makes the result null (no mixing of periods).
  ``cap_mm`` is the pv1 ``cap`` value on the session itself (``enterprise_value``); without a cap frame such a
  field is skipped. Expressions are parsed into polars expressions (items, numbers, ``+ - * /``, parentheses): no
  ``eval``. A non-finite result (division by zero) is null.
* Several versions of one (item, datadate) valid on d (a security fed by two gvkeys, or clipped links): the one with
  the latest ``valid_from`` wins, ties broken by the larger ``fyr``, ``fyear``, ``fqtr``, then value (fundamentals_pit's
  own rule), so the result does not depend on row order.
* YTD items (quarterly table, name ends in ``y``: ``capxy``, ``oancfy``): quarterly value = YTD minus the previous
  quarter's YTD of the same fiscal year, both taken from the versions valid on d. Fiscal Q1 = YTD. The previous
  quarter must be (same fyear, same ``fyr``, fqtr - 1) with a ``datadate`` 1..``YTD_MAX_GAP_DAYS`` days earlier: a
  change of the fiscal-year-end month (``fyr``) starts a new sequence, so nothing is differenced across it (the new
  calendar's fiscal Q1 = YTD; any other quarter without a same-``fyr`` predecessor is null). A gap, a reset or a
  missing previous quarter gives null (never the raw YTD, which would be a multi-quarter total). A null ``fyr``
  matches only a null ``fyr``.
* Fields of an as-reported dataset (``ZERO_AS_MISSING``: fundamental2, BRAIN's XBRL footnotes) are null where the
  Compustat value is 0: Compustat fills a 0 where the filing reports nothing (batch 12: the as-reported field covers
  only the names with a nonzero item).
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from pathlib import Path

import polars as pl

from alphalab.build.features_pv1 import UPLOAD_PREFIX, write_wide
from alphalab.build.master import _git_commit
from alphalab.fields.field_map import FieldSpec
from alphalab.lake.client import LakeClient

log = logging.getLogger(__name__)
ZERO_AS_MISSING = ("fundamental2",)

PIT_PREFIX = "alphalab/fundamentals_pit/"
CALENDAR_KEY = "alphalab/master/calendar.parquet"
CAP_PREFIX = "alphalab/features/cap/"
DATASET = "fundamental6"
STALE_DAYS = 450
YTD_MAX_GAP_DAYS = 135  # one fiscal quarter is ~91 days; longer = a gap or a fiscal-year-end change
CAP_TOKEN = "cap_mm"
MAX_ITEMS_PER_CHUNK = 25
SEC_BATCH = 500
DEFAULT_YEARS = range(2009, 2027)

_TOKEN = re.compile(r"\s*(?:([A-Za-z_][A-Za-z0-9_]*)|(\d+(?:\.\d+)?)|([-+*/()]))")


def _tokens(expr: str) -> list[tuple[str, str]]:
    out, pos = [], 0
    expr = expr.strip()
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        if not m:
            raise ValueError(f"bad character in expression {expr!r} at {pos}")
        pos = m.end()
        name, num, op = m.groups()
        out.append(("name", name) if name else ("num", num) if num else ("op", op))
    return out


def parse_expr(expr: str) -> tuple[pl.Expr, list[str]]:
    """Parse ``expr`` into (polars expression over columns named by the tokens, referenced names in order).

    Grammar: sum := prod (('+'|'-') prod)*; prod := unary (('*'|'/') unary)*; unary := '-' unary | atom;
    atom := name | number | '(' sum ')'. Anything else raises ValueError.
    """
    toks = _tokens(expr)
    names: list[str] = []
    pos = 0

    def peek() -> tuple[str, str] | None:
        return toks[pos] if pos < len(toks) else None

    def take() -> tuple[str, str]:
        nonlocal pos
        tok = toks[pos]
        pos += 1
        return tok

    def sum_() -> pl.Expr:
        left = prod()
        while (t := peek()) and t[0] == "op" and t[1] in "+-":
            take()
            right = prod()
            left = left + right if t[1] == "+" else left - right
        return left

    def prod() -> pl.Expr:
        left = unary()
        while (t := peek()) and t[0] == "op" and t[1] in "*/":
            take()
            right = unary()
            left = left * right if t[1] == "*" else left / right
        return left

    def unary() -> pl.Expr:
        t = peek()
        if t == ("op", "-"):
            take()
            return -unary()
        return atom()

    def atom() -> pl.Expr:
        if peek() is None:
            raise ValueError(f"unexpected end of expression {expr!r}")
        kind, val = take()
        if kind == "name":
            if val not in names:
                names.append(val)
            return pl.col(val)
        if kind == "num":
            return pl.lit(float(val))
        if val == "(":
            inner = sum_()
            if peek() != ("op", ")"):
                raise ValueError(f"missing ) in expression {expr!r}")
            take()
            return inner
        raise ValueError(f"unexpected {val!r} in expression {expr!r}")

    result = sum_()
    if pos != len(toks):
        raise ValueError(f"trailing tokens in expression {expr!r}")
    return result, names


def _recipe(spec: FieldSpec) -> tuple[pl.Expr, list[str], str]:
    """(expression over item columns, item names, table) for a compustat_item / compustat_expr spec."""
    p = spec.params
    if spec.family == "compustat_item":
        item = str(p["item"]).lower()
        return pl.col(item), [item], p["table"]
    if spec.family == "compustat_expr":
        expr, names = parse_expr(str(p["expr"]).lower())
        return expr, names, p["table"]
    raise ValueError(f"{spec.id}: family {spec.family!r} is not built by fundamental6 features")


def _is_ytd(table: str, item: str) -> bool:
    return table == "q" and item.endswith("y")


def _chunks(specs: list[FieldSpec]) -> list[list[FieldSpec]]:
    """Group specs of one table so that each group's item union stays small (one row load per group)."""
    out: list[list[FieldSpec]] = []
    cur: list[FieldSpec] = []
    items: set[str] = set()
    for s in specs:
        need = {i for i in _recipe(s)[1] if i != CAP_TOKEN}
        if cur and len(items | need) > MAX_ITEMS_PER_CHUNK:
            out.append(cur)
            cur, items = [], set()
        cur.append(s)
        items |= need
    if cur:
        out.append(cur)
    return out


def _events(rows: pl.DataFrame, y0: dt.date, y1: dt.date) -> pl.DataFrame:
    """(sec_id, e): each security's year start plus every date inside the year where a version starts or ends."""
    return pl.concat([
        rows.select("sec_id", pl.col("valid_from").clip(lower_bound=y0).alias("e")),
        rows.filter(pl.col("valid_to").is_not_null()).select("sec_id", (pl.col("valid_to") + pl.duration(days=1)).alias("e")),
        rows.select("sec_id", pl.lit(y0).alias("e")),
    ]).filter(pl.col("e").is_between(y0, y1)).unique().sort("sec_id", "e")


def _state(rows: pl.DataFrame, items: list[str], table: str, y0: dt.date, y1: dt.date) -> pl.DataFrame:
    """``_state_batch`` over batches of ``SEC_BATCH`` securities: the events x rows join stays bounded.

    Per security the join holds (events ~10-20) x (rows ~ items x periods x versions); 500 securities per batch is
    roughly 2-4M intermediate rows, independent of the universe size.
    """
    secs = rows["sec_id"].unique().sort()
    if secs.is_empty():
        schema = {"sec_id": pl.Int64, "e": pl.Date, "datadate": pl.Date, **{i: pl.Float64 for i in items}}
        return pl.DataFrame(schema=schema)
    # every batch ends with the same columns (sec_id, e, datadate, *items): items absent from a batch are null columns
    parts = [
        _state_batch(rows.filter(pl.col("sec_id").is_in(secs[i:i + SEC_BATCH])), items, table, y0, y1)
        for i in range(0, len(secs), SEC_BATCH)
    ]
    return pl.concat(parts)


def _state_batch(rows: pl.DataFrame, items: list[str], table: str, y0: dt.date, y1: dt.date) -> pl.DataFrame:
    """Per (sec_id, e): ``datadate`` of the latest period valid at e and one column per item (quarterly for YTD).

    Rows of ``e`` with nothing valid are kept with null ``datadate`` (they end the carry-forward of the previous
    event).
    """
    events = _events(rows, y0, y1)
    valid = (
        events.join(rows, on="sec_id")
        .filter((pl.col("valid_from") <= pl.col("e")) & (pl.col("valid_to").is_null() | (pl.col("valid_to") >= pl.col("e"))))
        # stable, fully ordered: the last row per key is the latest version, then the larger fyr/fyear/fqtr/value
        .sort("valid_from", "fyr", "fyear", "fqtr", "value", nulls_last=False, maintain_order=True)
        .unique(subset=["sec_id", "e", "item", "datadate"], keep="last", maintain_order=True)
        .select("sec_id", "e", "item", "datadate", "fyear", "fqtr", "fyr", "value")
    )
    ytd = [i for i in items if _is_ytd(table, i)]
    if ytd:
        seq = ["sec_id", "e", "item", "fyear", "fqtr", "_fyr"]  # same fiscal year AND same fiscal-year-end month
        valid = valid.with_columns(pl.col("fyr").fill_null(-1).alias("_fyr"))
        prev = (
            valid.filter(pl.col("item").is_in(ytd))
            .select("sec_id", "e", "item", "fyear", (pl.col("fqtr") + 1).alias("fqtr"), "_fyr",
                    pl.col("datadate").alias("_pd"), pl.col("value").alias("_pv"))
            .sort("_pd", maintain_order=True)
            .unique(subset=seq, keep="last", maintain_order=True)  # one predecessor: the latest period
        )
        gap = (pl.col("datadate") - pl.col("_pd")).dt.total_days()
        quarterly = (
            pl.when(pl.col("fqtr") == 1).then(pl.col("value"))
            .when(pl.col("_pv").is_not_null() & (gap >= 1) & (gap <= YTD_MAX_GAP_DAYS)).then(pl.col("value") - pl.col("_pv"))
            .otherwise(None)
        )
        valid = (
            valid.join(prev, on=seq, how="left")
            .with_columns(pl.when(pl.col("item").is_in(ytd)).then(quarterly).otherwise(pl.col("value")).alias("value"))
            .drop("_pd", "_pv", "_fyr")
        )
    latest = valid.group_by("sec_id", "e").agg(pl.col("datadate").max().alias("_p"))
    at_p = valid.join(latest, on=["sec_id", "e"]).filter(pl.col("datadate") == pl.col("_p"))
    wide = at_p.pivot(on="item", index=["sec_id", "e", "datadate"], values="value", aggregate_function="first")
    wide = wide.with_columns([pl.lit(None, dtype=pl.Float64).alias(i) for i in items if i not in wide.columns])
    return events.join(wide.select("sec_id", "e", "datadate", *items), on=["sec_id", "e"], how="left")


def _field_long(
    spec: FieldSpec, state: pl.DataFrame, sessions: list[dt.date], cap_long: pl.DataFrame | None
) -> pl.DataFrame:
    expr, names, _ = _recipe(spec)
    secs = state.select("sec_id").unique()
    grid = secs.join(pl.DataFrame({"date": sessions}), how="cross").sort("date")
    asof = grid.join_asof(
        state.sort("e"), left_on="date", right_on="e", by="sec_id", strategy="backward", check_sortedness=False
    )
    if CAP_TOKEN in names:
        asof = asof.join(cap_long, on=["date", "sec_id"], how="left")
    value = expr.cast(pl.Float64)
    value = pl.when(value.is_finite()).then(value)
    if spec.dataset in ZERO_AS_MISSING:  # as-reported (XBRL) data has no value where Compustat fills a 0
        value = pl.when(value != 0).then(value)
    stale = (pl.col("date") - pl.col("datadate")).dt.total_days() > STALE_DAYS
    return asof.select(
        "date", "sec_id",
        pl.when(pl.col("datadate").is_not_null() & ~stale).then(value).alias(spec.id),
    )


def build_fnd6(
    pit: pl.LazyFrame,
    specs: list[FieldSpec],
    calendar: list[dt.date],
    cap: pl.DataFrame | None,
    out_root: Path,
    years: range,
) -> list[str]:
    """Write every field of ``specs`` for ``years`` under ``out_root/<field>/year=YYYY.parquet``; returns names.

    ``pit``: fundamentals_pit long rows (all tables). ``cap``: wide pv1 ``cap`` (date + one column per sec_id; may
    span several years), also fixing the output columns when given. One year at a time, each chunk of fields loads
    only its items' rows whose validity overlaps the year and whose period is recent enough to matter.
    """
    out_root = Path(out_root)
    if "fyr" not in pit.collect_schema().names():
        raise ValueError("fundamentals_pit has no fyr column (built before fyr was carried): rebuild it with "
                         "`alab build fundamentals` first")
    commit, built_at = _git_commit(), dt.datetime.now(dt.timezone.utc).isoformat()
    inputs = {"fundamentals_pit": PIT_PREFIX, "cap": CAP_PREFIX, "calendar": CALENDAR_KEY}
    by_table: dict[str, list[FieldSpec]] = {}
    for s in specs:
        by_table.setdefault(_recipe(s)[2], []).append(s)
    written: dict[str, None] = {}
    for year in years:
        y0, y1 = dt.date(year, 1, 1), dt.date(year, 12, 31)
        sessions = sorted(d for d in calendar if d.year == year)
        if not sessions:
            log.info("%d: no sessions, skipped", year)
            continue
        cap_year = cap.filter(pl.col("date").dt.year() == year) if cap is not None else None
        if cap_year is not None and cap_year.is_empty():
            cap_year = None
        cap_long = columns = None
        if cap_year is not None:
            cap_long = cap_year.unpivot(index="date", variable_name="sec_id", value_name=CAP_TOKEN).with_columns(
                pl.col("sec_id").cast(pl.Int64)
            )
            columns = sorted(int(c) for c in cap_year.columns if c != "date")
        cutoff = y0 - dt.timedelta(days=STALE_DAYS + YTD_MAX_GAP_DAYS)
        for table, tspecs in by_table.items():
            for chunk in _chunks(tspecs):
                items = sorted({i for s in chunk for i in _recipe(s)[1] if i != CAP_TOKEN})
                rows = (
                    pit.filter(
                        (pl.col("table") == table) & pl.col("item").is_in(items)
                        & (pl.col("valid_from") <= y1) & (pl.col("valid_to").is_null() | (pl.col("valid_to") >= y0))
                        & (pl.col("datadate") >= cutoff)
                    )
                    .select("sec_id", "item", "datadate", "fyear", "fqtr", "fyr", "value", "valid_from", "valid_to")
                    .collect()
                )
                for spec in chunk:
                    _, names, _ = _recipe(spec)
                    if CAP_TOKEN in names and cap_long is None:
                        log.warning("%s: needs cap, none for %d; skipped", spec.id, year)
                        continue
                    own = [i for i in names if i != CAP_TOKEN]
                    srows = rows.filter(pl.col("item").is_in(own))
                    if srows.is_empty():
                        log.warning("%s: no fundamentals_pit rows overlap %d; no file written", spec.id, year)
                        continue
                    long = _field_long(spec, _state(srows, own, table, y0, y1), sessions, cap_long)
                    meta = {
                        "rule": {"family": spec.family, "params": spec.params}, "kind": "MATRIX", "dataset": spec.dataset,
                        "inputs": inputs, "git_commit": commit, "built_at": built_at,
                    }
                    write_wide(long, spec.id, out_root, columns, meta)
                    written[spec.id] = None
        log.info("%d: %d fields written so far", year, len(written))
    return [s.id for s in specs if s.id in written]


def compustat_specs(specs: dict[str, FieldSpec], fields: set[str] | None = None) -> list[FieldSpec]:
    """The MATRIX Compustat-recipe fields (``compustat_item`` / ``compustat_expr``) of ANY dataset (fundamental6, and
    analyst4's actual values), optionally restricted to ``fields``."""
    return [s for s in specs.values()
            if s.family in ("compustat_item", "compustat_expr") and (fields is None or s.id in fields)]


def build_features_fnd6(client: LakeClient, years: range = DEFAULT_YEARS, fields: set[str] | None = None) -> list[str]:
    """Build the Compustat-recipe fields (``compustat_specs``) into the local mirror year by year, uploading every
    file written to the same key."""
    from alphalab.fields.field_map import load_field_map

    specs = compustat_specs(load_field_map(), fields)
    pit_dir = Path(client.mirror(PIT_PREFIX))
    pit = pl.scan_parquet(str(pit_dir / "table=*" / "year=*.parquet"), hive_partitioning=False)
    client.mirror(CALENDAR_KEY)
    calendar = pl.read_parquet(client.local_path(CALENDAR_KEY))["date"].sort().to_list()
    client.mirror(CAP_PREFIX)
    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    names: dict[str, None] = {}
    for year in years:
        cap_path = client.local_path(f"{CAP_PREFIX}year={year}.parquet")
        cap = pl.read_parquet(cap_path) if cap_path.exists() else None
        built = build_fnd6(pit, specs, calendar, cap, out_root, range(year, year + 1))
        for field in built:
            names[field] = None
            for suffix in ("parquet", "meta.json"):
                path = out_root / field / f"year={year}.{suffix}"
                if path.exists():
                    client.put_file(path, f"{UPLOAD_PREFIX}{field}/{path.name}")
        del cap
    return list(names)
