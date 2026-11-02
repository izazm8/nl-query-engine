"""Module 6 helper: turn date tokens into real dates.

The LLM never does calendar maths. It writes tokens like "@today-7d" or
"@start_of_week", and this file converts them. Tokens also keep the golden
tests valid on any day, because "@today" means whatever today is.

Run from the project root to see every token resolved for today:
    python -m engine.dates
"""
import calendar
import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

DEFAULT_TZ = "Asia/Karachi"     # "today" depends on the account's time zone

REL_RE = re.compile(r"^@today([+-])(\d+)d$")   # @today+7d, @today-180d
ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")     # 2024-01-01


def today_in(tz: str = DEFAULT_TZ) -> date:
    """Today's date in a given time zone (1 a.m. in Lahore is still yesterday in UTC)."""
    return datetime.now(ZoneInfo(tz)).date()


def _named(token: str, today: date):
    if token == "@today":
        return today
    if token == "@start_of_week":                   # weeks start on Monday
        return today - timedelta(days=today.weekday())
    if token == "@end_of_week":
        return today - timedelta(days=today.weekday()) + timedelta(days=6)
    if token == "@start_of_month":
        return today.replace(day=1)
    if token == "@end_of_month":
        return today.replace(day=calendar.monthrange(today.year, today.month)[1])
    if token == "@start_of_last_year":
        return date(today.year - 1, 1, 1)
    if token == "@end_of_last_year":
        return date(today.year - 1, 12, 31)
    return None


def resolve(token: str, today: date | None = None) -> date:
    """Convert a date token or ISO string into a date. Raises ValueError if unknown."""
    today = today or today_in()
    named = _named(token, today)
    if named is not None:
        return named
    m = REL_RE.match(token)
    if m:
        days = int(m.group(2))
        return today + timedelta(days=days if m.group(1) == "+" else -days)
    if ISO_RE.match(token):
        return date.fromisoformat(token)
    raise ValueError(f"unknown date token {token!r}")


def main():
    today = today_in()
    print(f"Today in {DEFAULT_TZ}: {today} ({today:%A})\n")
    for t in ["@today", "@today+1d", "@today-7d", "@today-180d", "@start_of_week", "@end_of_week",
              "@start_of_month", "@end_of_month", "@start_of_last_year", "@end_of_last_year", "2024-01-01"]:
        print(f"  {t:<22} -> {resolve(t, today)}")


if __name__ == "__main__":
    main()
