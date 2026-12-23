"""Validate a BYOD mapping against live data. `execute(sql) -> list[dict]` lets this run on Spark, a SQL
warehouse, or fakes in unit tests. Everything executed is a read-only SELECT over the mapped sources.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

from .contract import ENTITIES, FACT_ENTITIES, REFERENCES
from .mapping import check_structure, mapped_entities, render_select

Execute = Callable[[str], list[dict]]


@dataclass
class Check:
    entity: str
    check: str
    status: str  # PASS | WARN | FAIL
    detail: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Report:
    checks: list[Check]

    @property
    def ok(self) -> bool:
        return not any(c.status == "FAIL" for c in self.checks)

    @property
    def counts(self) -> dict:
        out = {"PASS": 0, "WARN": 0, "FAIL": 0}
        for c in self.checks:
            out[c.status] += 1
        return out

    def to_markdown(self) -> str:
        icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}
        rows = "\n".join(f"| {icon[c.status]} | {c.entity} | {c.check} | {c.detail} |" for c in self.checks)
        c = self.counts
        verdict = "ready to export" if self.ok else "fix the ❌ items and validate again"
        return (f"**BYOD validation: {c['PASS']} pass · {c['WARN']} warn · {c['FAIL']} fail — {verdict}**\n\n"
                f"| | Entity | Check | Detail |\n|---|---|---|---|\n{rows}")


def _num(rows: list[dict], key: str, default: float = 0.0) -> float:
    if not rows:
        return default
    v = rows[0].get(key)
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def validate(mapping: dict, execute: Execute) -> Report:
    checks: list[Check] = []
    problems = check_structure(mapping)
    for p in problems:
        checks.append(Check("mapping", "structure", "FAIL", p))
    if problems:
        return Report(checks)

    compiled: dict[str, str] = {}
    for name in mapped_entities(mapping):
        ent = ENTITIES[name]
        sql = render_select(name, mapping)
        # 1. compiles
        try:
            execute(f"SELECT * FROM ({sql}) LIMIT 0")
        except Exception as e:  # noqa: BLE001
            checks.append(Check(name, "compiles", "FAIL", str(e).splitlines()[0][:300]))
            continue
        compiled[name] = sql
        checks.append(Check(name, "compiles", "PASS", f"source {mapping['entities'][name]['source']}"))

        # 2. volume, key nulls, key uniqueness
        key = ", ".join(f"`{k}`" for k in ent.keys)
        null_pred = " OR ".join(f"`{k}` IS NULL" for k in ent.keys)
        rows = execute(
            f"SELECT count(*) AS n, count_if({null_pred}) AS null_keys, "
            f"count(*) - count(DISTINCT {key}) AS dup_keys FROM ({sql})")
        n, nulls, dups = _num(rows, "n"), _num(rows, "null_keys"), _num(rows, "dup_keys")
        if n == 0:
            checks.append(Check(name, "rows", "FAIL", "no rows (check the source, filter and window_days)"))
            continue
        checks.append(Check(name, "rows", "PASS", f"{int(n):,} rows in window"))
        null_rate = nulls / n
        checks.append(Check(name, "keys not null", "PASS" if null_rate <= 0.01 else ("WARN" if null_rate <= 0.05 else "FAIL"),
                            f"{null_rate:.2%} rows with a NULL key ({', '.join(ent.keys)})"))
        dup_rate = dups / n
        checks.append(Check(name, "keys unique", "PASS" if dups == 0 else ("WARN" if dup_rate <= 0.01 else "FAIL"),
                            f"{int(dups):,} duplicate keys ({dup_rate:.2%}); duplicates are de-duplicated by the pipeline"))

        # 3. types: raw expressions that don't cast to the contract type
        raw = render_select(name, mapping, cast=False)
        spec_cols = (mapping["entities"][name].get("columns") or {})
        mapped_cols = [c for c in ent.columns if c.name in spec_cols]
        if mapped_cols:
            parts = ", ".join(
                f"count_if(`{c.name}` IS NOT NULL AND try_cast(`{c.name}` AS {c.type}) IS NULL) AS `{c.name}`"
                for c in mapped_cols)
            bad = (execute(f"SELECT {parts} FROM ({raw})") or [{}])[0]
            failing = {k: int(v) for k, v in bad.items() if v and int(v) > 0}
            if failing:
                checks.append(Check(name, "types", "FAIL" if any(v / n > 0.05 for v in failing.values()) else "WARN",
                                    "values that don't cast: " + ", ".join(f"{k}={v:,}" for k, v in failing.items())))
            else:
                checks.append(Check(name, "types", "PASS", f"{len(mapped_cols)} mapped columns cast cleanly"))

        # 4. allowed values (domain)
        for c in ent.columns:
            if not c.allowed or c.name not in spec_cols:
                continue
            allowed = ", ".join("'" + a.replace("'", "''") + "'" for a in c.allowed)
            r = execute(f"SELECT count_if(`{c.name}` IS NOT NULL AND `{c.name}` NOT IN ({allowed})) AS bad, "
                        f"slice(collect_set(CASE WHEN `{c.name}` NOT IN ({allowed}) THEN `{c.name}` END), 1, 5) AS sample "
                        f"FROM ({sql})")
            bad_n = _num(r, "bad")
            if bad_n:
                sample = (r[0].get("sample") if r else None) or []
                checks.append(Check(name, f"values of {c.name}", "WARN",
                                    f"{int(bad_n):,} rows outside {list(c.allowed)} e.g. {sample} — map them with CASE"))

        # 5. time window (facts only; dimensions are exported whole)
        if ent.time_column and name in FACT_ENTITIES:
            r = execute(f"SELECT min(`{ent.time_column}`) AS lo, max(`{ent.time_column}`) AS hi, "
                        f"count(DISTINCT to_date(`{ent.time_column}`)) AS days, "
                        f"max(c) AS max_per_day FROM (SELECT `{ent.time_column}`, count(*) OVER "
                        f"(PARTITION BY to_date(`{ent.time_column}`)) AS c FROM ({sql}))")
            lo, hi = (r[0].get("lo"), r[0].get("hi")) if r else (None, None)
            days, per_day = _num(r, "days"), _num(r, "max_per_day")
            cap = int(mapping.get("max_rows_per_day", 250000))
            status = "PASS" if days >= 7 else "WARN"
            detail = f"{lo} → {hi} ({int(days)} days)"
            if per_day > cap:
                status, detail = "WARN", detail + f"; busiest day {int(per_day):,} rows > cap {cap:,} (export samples)"
            checks.append(Check(name, "time window", status, detail))

    # 6. referential integrity
    for child, ccol, parent, pcol, warn_below, fail_below in REFERENCES:
        if child not in compiled or parent not in compiled:
            continue
        r = execute(f"SELECT avg(CASE WHEN p.`{pcol}` IS NOT NULL THEN 1.0 ELSE 0.0 END) AS match_rate "
                    f"FROM (SELECT DISTINCT `{ccol}` FROM ({compiled[child]}) WHERE `{ccol}` IS NOT NULL) c "
                    f"LEFT JOIN (SELECT DISTINCT `{pcol}` FROM ({compiled[parent]})) p ON c.`{ccol}` = p.`{pcol}`")
        rate = _num(r, "match_rate", 1.0)
        status = "PASS" if rate >= warn_below else ("WARN" if rate >= fail_below else "FAIL")
        checks.append(Check(child, f"{ccol} → {parent}", status, f"{rate:.1%} of distinct {ccol} values found in {parent}"))

    # 7. PII inventory (informational)
    pii = [f"{e}.{c.name}" for e in compiled for c in ENTITIES[e].columns
           if c.pii and c.name in (mapping["entities"][e].get("columns") or {})]
    if pii:
        checks.append(Check("all", "PII", "PASS",
                            "mapped PII columns (masked in silver for non-members of launchpad_pii_readers): " + ", ".join(pii)))
    return Report(checks)
