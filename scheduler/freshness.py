"""Does the published dataset actually contain recent data?

A green run is not a fresh run. Every fetch in ``daily_update`` is guarded with a
cache fallback — deliberately, so one dead source cannot stop the other five
publishing — which means a source that quietly stops serving new days looks
*identical to success*: the job is green, the Atlas rebuilds, and the numbers simply
stop moving. The SNB served a frozen cube for a year with HTTP 200. The scenario
sheet served a payload stamped 2026-08-19 for three weeks because a FRED call failed
inside a ``try``. Neither showed up as a failure anywhere.

This module is the check that turns silence into a signal. Two questions, because
they fail differently:

**Absolute** — is this series behind *today*? This is the one that catches a
whole-pipeline freeze, and it is exactly what ``daily_update.audit_staleness``
cannot see: that check measures each market against the freshest market, so if
everything stops together, every market is equally stale and nothing is reported.

**Relative** — is this series behind the *other* markets? Catches one source dying
while the rest keep moving, which the absolute check can miss when a market's own
cadence is genuinely slow.

No hand-set per-market budget
-----------------------------
Markets publish on different rhythms — Treasury same-day, the BoE and MoF at T+1,
the SNB slower, and every one of them takes its own public holidays. A fixed
"stale after N days" threshold would either cry wolf on Switzerland or sleep through
a dead US feed. So the budget is **derived from each series' own recent behaviour**:
the longest quiet spell it has had lately, plus a grace margin. A series is stale
when it has gone quiet for materially longer than it normally does — which needs no
per-market table and adapts automatically when a publisher changes cadence.

Holidays and the year end
-------------------------
Business days are counted on each market's own holiday calendar (the ``holidays``
package: England for the UK, TARGET for Germany, US federal for the US, and the
national calendars for Japan, Canada and Switzerland), so a bank holiday never counts
against a series. Publishers also go quiet around Christmas on days that are not
holidays: the BoE published nothing from 18 to 23 December 2026, all ordinary business
days. So a series whose silence touches the year-end season (``YEAR_END``) earns
``YEAR_END_GRACE`` extra business days. A source that is still dark once that is used
up -- into the first week of January -- fails as before.

Announced pauses are stated, not guessed (``PUBLICATION_PAUSES``). The BoE stops
publishing its yield curves over Christmas and New Year -- in 2026 from Friday
18 December to Monday 4 January, backfilling the missed days on return -- and says it
intends to do so every year. Business days inside such a window do not count against
that market.

Usage:
    python -m scheduler.freshness            # print the report
    python -m scheduler.freshness --check    # exit 1 if anything is stale (CI gate)
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

try:                                    # optional: without it, weekends only
    import holidays as _holidays
except ImportError:                     # pragma: no cover
    _holidays = None

logger = logging.getLogger("scheduler.freshness")
ROOT = Path(__file__).resolve().parent.parent
DAILY = ROOT / "viz" / "data_daily.parquet"

CADENCE_WINDOW_DAYS = 180   # how much recent history defines "how this series behaves"
GRACE_BUSINESS_DAYS = 2     # slack on top of its own worst recent gap
MIN_BUDGET_DAYS = 3         # floor: never alarm on a normal weekend + one holiday
RELATIVE_STALE_DAYS = 14    # calendar days behind the freshest series (the second check)
YEAR_END = ((12, 15), (1, 5))   # (month, day) .. (month, day): the Christmas quiet season
YEAR_END_GRACE = 5              # extra business days for a silence that touches it

# Announced publication pauses: market -> ((month, day) start, (month, day) end, source).
# Business days inside the window (which may run over the new year) are not counted.
PUBLICATION_PAUSES = {
    "UK": ((12, 18), (1, 4),
           "BoE festive pause: last publication 18 Dec, resumes 4 Jan, annual from 2026"),
}

# Each market's holiday calendar, as ``holidays`` arguments.
MARKET_CALENDARS = {
    "US": ("country", "US", None), "UK": ("country", "GB", "ENG"),
    "DE": ("financial", "XECB", None), "JP": ("country", "JP", None),
    "CA": ("country", "CA", None), "CH": ("country", "CH", None),
}

# BATCH PUBLISHERS — where the derived budget is wrong, and why.
#
# Deriving the budget from observation spacing silently assumes a source publishes each
# day's data on that day. For a source that publishes DAILY data in MONTHLY BATCHES the
# two quantities come apart completely: the SNB `rendoblim` cube contains every business
# day (so consecutive observations are one business day apart, giving a ~5-day budget)
# but is refreshed roughly monthly, covering through the previous month end. Verified
# against the source: on 2026-08-19 it ended 2026-07-31; on 2026-09-09 it ended
# 2026-08-31. Judged on its observation spacing it is "stale" for three weeks out of
# every four -- crying wolf on precisely the market the derived rule was meant to spare.
#
# Publication lag cannot be read off the observation dates, so for these it has to be
# stated: one publication period plus slack. The value alarms only if the source misses
# a whole further period, which is a real failure rather than its normal rhythm.
BATCH_PUBLISHERS = {
    "CH:nominal": (30, "SNB rendoblim cube: daily observations, refreshed ~monthly"),
}


def market_holidays(market: str | None, start: date, end: date) -> list:
    """The market's holidays between ``start`` and ``end`` (empty if unknown, or if the
    ``holidays`` package is not installed)."""
    spec = MARKET_CALENDARS.get((market or "").split(":")[0])
    if spec is None or _holidays is None:
        return []
    kind, code, subdiv = spec
    years = range(start.year, end.year + 1)
    try:
        cal = (_holidays.financial_holidays(code, years=years) if kind == "financial"
               else _holidays.country_holidays(code, subdiv=subdiv, years=years))
    except Exception:                                           # noqa: BLE001
        return []
    return sorted(d for d in cal if start <= d <= end)


def pause_days(market: str | None, start: date, end: date) -> list:
    """Dates between ``start`` and ``end`` that fall in the market's announced
    publication pause, if it has one."""
    spec = PUBLICATION_PAUSES.get((market or "").split(":")[0])
    if spec is None:
        return []
    (m0, d0), (m1, d1), _ = spec
    out = []
    for y in range(start.year - 1, end.year + 1):
        a = date(y, m0, d0)
        b = date(y + 1 if (m1, d1) < (m0, d0) else y, m1, d1)
        lo, hi = max(a, start), min(b, end)
        if lo <= hi:
            out += [d.date() for d in pd.date_range(lo, hi)]
    return sorted(set(out))


def business_days_between(start: date, end: date, holidays=()) -> int:
    """Business days from ``start`` to ``end``: weekends and the given holidays excluded."""
    return int(np.busday_count(np.datetime64(start, "D"), np.datetime64(end, "D"),
                               holidays=[np.datetime64(h, "D") for h in holidays]))


def touches_year_end(start: date, end: date) -> bool:
    """Whether the span ``start``..``end`` overlaps the year-end season."""
    (m0, d0), (m1, d1) = YEAR_END
    for y in range(start.year - 1, end.year + 1):
        s0, s1 = date(y, m0, d0), date(y + 1, m1, d1)
        if start <= s1 and end >= s0:
            return True
    return False


def cadence_budget(dates, window_days: int = CADENCE_WINDOW_DAYS,
                   grace: int = GRACE_BUSINESS_DAYS,
                   floor: int = MIN_BUDGET_DAYS, market: str | None = None) -> int:
    """How long this series is allowed to go quiet, in business days, judged by how
    long it *normally* goes quiet.

    Takes the largest business-day gap between consecutive observations over the
    trailing ``window_days`` and adds ``grace``. A daily curve earns a small budget;
    a series that genuinely publishes weekly earns a larger one, without anyone
    having to write that down per market.
    """
    d = sorted({pd.Timestamp(x).date() for x in dates})
    if len(d) < 2:
        return max(floor, grace)
    cutoff = d[-1] - pd.Timedelta(days=window_days).to_pytimedelta()
    recent = [x for x in d if x >= cutoff]
    if len(recent) < 2:
        recent = d[-2:]
    hols = market_holidays(market, recent[0], recent[-1])
    worst = max(business_days_between(a, b, hols) for a, b in zip(recent, recent[1:]))
    return max(floor, worst + grace)


@dataclass
class Verdict:
    key: str
    last: date
    behind: int          # business days behind as_of
    budget: int          # its allowance: derived from cadence, or a stated batch period
    behind_newest: int   # calendar days behind the freshest series
    stale: bool          # absolute breach
    lagging: bool        # relative breach
    basis: str = "cadence"   # where the budget came from, for the report

    @property
    def status(self) -> str:
        if self.stale:
            return "STALE"
        return "LAGGING" if self.lagging else "ok"


def series_last_dates(path: Path = DAILY) -> dict:
    """{"US:nominal": [dates...]} from the canonical dataset."""
    df = pd.read_parquet(path, columns=["country", "instrument", "date"])
    df["date"] = pd.to_datetime(df["date"])
    out = {}
    for (c, inst), g in df.groupby(["country", "instrument"], observed=True):
        out[f"{c}:{inst}"] = sorted(set(g["date"].dt.date))
    return out


def audit(series: dict, as_of: date | None = None,
          relative_days: int = RELATIVE_STALE_DAYS, **budget_kw) -> list:
    """Verdict per series, worst first."""
    as_of = as_of or date.today()
    if not series:
        return []
    newest = max(d[-1] for d in series.values() if d)
    out = []
    for key, dates in series.items():
        if not dates:
            continue
        last = dates[-1]
        if key in BATCH_PUBLISHERS:
            budget, basis = BATCH_PUBLISHERS[key]
        else:
            budget, basis = cadence_budget(dates, market=key, **budget_kw), "cadence"
        paused = pause_days(key, last, as_of)
        behind = business_days_between(last, as_of,
                                       market_holidays(key, last, as_of) + paused)
        if paused:
            basis += " + " + PUBLICATION_PAUSES[key.split(":")[0]][2].split(":")[0]
        elif touches_year_end(last, as_of):     # an announced pause replaces the guess
            budget += YEAR_END_GRACE
            basis += " + year end"
        behind_newest = (newest - last).days
        out.append(Verdict(key=key, last=last, behind=behind, budget=budget,
                           behind_newest=behind_newest,
                           stale=behind > budget,
                           # A batch publisher is *expected* to trail the daily markets
                           # by up to a full period, so the relative check would fire on
                           # it every month for no reason. Its absolute budget above is
                           # the meaningful test.
                           lagging=basis.startswith("cadence") and behind_newest > relative_days,
                           basis=basis))
    return sorted(out, key=lambda v: (-v.behind, v.key))


def annotate(level: str, message: str) -> None:
    """Emit a GitHub Actions annotation when running in CI, so a problem lands in the
    run's summary UI instead of at line 700 of a log nobody opens. A plain log line
    everywhere else."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::{level}::{message}", flush=True)
    (logger.error if level == "error" else logger.warning)(message)


def report(verdicts: list, annotate_ci: bool = True) -> str:
    """Human-readable table; annotates each breach when in CI."""
    if not verdicts:
        return "freshness: no series found"
    width = max(len(v.key) for v in verdicts)
    lines = [f"{'series'.ljust(width)}  last         behind  budget  vs newest  status  basis",
             "-" * (width + 54)]
    for v in verdicts:
        lines.append(f"{v.key.ljust(width)}  {v.last}  {v.behind:>6}  {v.budget:>6}"
                     f"  {v.behind_newest:>9}  {v.status:<7} {v.basis}")
        if annotate_ci and v.stale:
            why = ("its own recent cadence" if v.basis.startswith("cadence")
                   else f"its publication period ({v.basis})")
            annotate("error", f"STALE: {v.key} ends {v.last} — {v.behind} business days "
                              f"behind today, against a {v.budget}-day budget from "
                              f"{why}. The upstream source has probably stopped "
                              f"publishing or changed shape.")
        elif annotate_ci and v.lagging:
            annotate("warning", f"LAGGING: {v.key} ends {v.last} — {v.behind_newest} days "
                                f"behind the freshest market. Within its own cadence, so "
                                f"this is a slow publisher rather than a dead one.")
    return "\n".join(lines)


def check(path: Path = DAILY, as_of: date | None = None) -> tuple:
    """(verdicts, n_stale). Reads the canonical dataset."""
    verdicts = audit(series_last_dates(path), as_of=as_of)
    return verdicts, sum(v.stale for v in verdicts)


def _main() -> None:
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if any series is stale (CI gate)")
    ap.add_argument("--path", type=Path, default=DAILY)
    a = ap.parse_args()
    if not a.path.exists():
        msg = f"canonical dataset missing: {a.path} — nothing to check"
        annotate("error", msg)
        raise SystemExit(1 if a.check else 0)
    verdicts, n_stale = check(a.path)
    print("\n=== data freshness ===")
    print(report(verdicts))
    print(f"{n_stale}/{len(verdicts)} series stale")
    if a.check and n_stale:
        raise SystemExit(1)


if __name__ == "__main__":
    _main()
