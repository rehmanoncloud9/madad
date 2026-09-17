"""iCalendar export (F-cal): revision plans and assessments in .ics form.

Produces a minimal RFC 5545 VCALENDAR — date-based VEVENTs with proper
text escaping — that Outlook/Google/Apple Calendar all import. Offline,
no dependencies: the file IS the integration.
"""

from __future__ import annotations


class IcsError(Exception):
    pass


def _escape(text: str) -> str:
    """RFC 5545 TEXT escaping: backslash, semicolon, comma, newlines."""
    return (str(text).replace("\\", "\\\\")
            .replace(";", "\\;").replace(",", "\\,")
            .replace("\r\n", "\\n").replace("\n", "\\n"))


def _fold(line: str) -> list[str]:
    """RFC 5545 §3.1: content lines longer than 75 octets fold with CRLF +
    a single whitespace continuation."""
    encoded = line.encode("utf-8")
    if len(encoded) <= 75:
        return [line]
    parts, current = [], b""
    for ch in line:
        b = ch.encode("utf-8")
        limit = 75 if not parts else 74  # continuation lines start with a space
        if len(current) + len(b) > limit:
            parts.append(current.decode("utf-8"))
            current = b""
        current += b
    if current:
        parts.append(current.decode("utf-8"))
    return [parts[0]] + [" " + p for p in parts[1:]]


def build_calendar(events: list, calendar_name: str = "Madad") -> str:
    """events: [{date: 'YYYY-MM-DD', title, minutes (optional),
    description (optional)}] → RFC 5545 text. Dates only (all-day events):
    study blocks do not need clock times to be useful."""
    if not isinstance(events, list):
        raise IcsError("events must be a list")
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Madad//Study Scheduler//EN",
        f"X-WR-CALNAME:{_escape(calendar_name)}",
    ]
    for i, ev in enumerate(events, start=1):
        day = str(ev.get("date", ""))
        if len(day) != 10 or day[4] != "-" or day[7] != "-":
            raise IcsError(f"event {i}: date must be YYYY-MM-DD, got {day!r}")
        title = ev.get("title") or "Study block"
        lines += ["BEGIN:VEVENT",
                  f"UID:madad-{day}-{i}@local",
                  f"DTSTAMP:{day.replace('-', '')}T000000Z",
                  f"DTSTART;VALUE=DATE:{day.replace('-', '')}",
                  f"DTEND;VALUE=DATE:{_next_day(day).replace('-', '')}",
                  f"SUMMARY:{_escape(title)}"]
        desc_parts = []
        if ev.get("minutes"):
            desc_parts.append(f"planned {int(ev['minutes'])} min")
        if ev.get("description"):
            desc_parts.append(str(ev["description"]))
        if desc_parts:
            lines.append(f"DESCRIPTION:{_escape('; '.join(desc_parts))}")
        lines.append("END:VEVENT")
    lines.append("END:VCALENDAR")

    folded: list[str] = []
    for line in lines:
        folded.extend(_fold(line))
    return "\r\n".join(folded) + "\r\n"


def write_calendar(events: list, path: str,
                   calendar_name: str = "Madad") -> str:
    import os

    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(build_calendar(events, calendar_name=calendar_name))
    return path


def _next_day(day: str) -> str:
    import datetime

    d = datetime.date.fromisoformat(day) + datetime.timedelta(days=1)
    return d.isoformat()
