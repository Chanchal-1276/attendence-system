import csv
import json
import os
from datetime import date, datetime


CSV_FIELDNAMES = ["name", "login_time", "logout_time", "status"]


def parse_iso_datetime(value):
    if not value:
        return None

    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _read_rows(csv_path):
    if not os.path.exists(csv_path):
        return []

    with open(csv_path, "r", newline="") as file_handle:
        reader = csv.DictReader(file_handle)
        rows = []

        for row in reader:
            normalized = {field: "" for field in CSV_FIELDNAMES}
            for key, value in row.items():
                if key is None:
                    continue

                normalized_key = key.strip().lower().replace(" ", "_")
                if normalized_key in normalized:
                    normalized[normalized_key] = value.strip() if value is not None else ""

            rows.append(normalized)

    return rows


def _format_duration(duration_seconds):
    if duration_seconds is None:
        return "n/a"

    total_minutes = max(0, int(round(duration_seconds / 60)))
    hours, minutes = divmod(total_minutes, 60)
    if hours:
        return f"{hours}h {minutes}m"
    return f"{minutes}m"


def build_daily_snapshot(csv_path, active_users, target_date=None):
    rows = _read_rows(csv_path)
    report_date = target_date or date.today()

    todays_logins = []
    todays_logouts = []
    completed_sessions = []
    unique_users = set()

    for row in rows:
        name = row.get("name", "").strip()
        login_time = parse_iso_datetime(row.get("login_time", ""))
        logout_time = parse_iso_datetime(row.get("logout_time", ""))

        if name:
            unique_users.add(name)

        if login_time and login_time.date() == report_date:
            todays_logins.append(row)

        if logout_time and logout_time.date() == report_date:
            todays_logouts.append(row)

        if login_time and logout_time:
            duration_seconds = (logout_time - login_time).total_seconds()
            if duration_seconds >= 0:
                completed_sessions.append(
                    {
                        "name": name,
                        "login_time": login_time.isoformat(timespec="seconds"),
                        "logout_time": logout_time.isoformat(timespec="seconds"),
                        "duration_seconds": duration_seconds,
                    }
                )

    completed_sessions.sort(key=lambda item: item["duration_seconds"], reverse=True)
    session_durations = [item["duration_seconds"] for item in completed_sessions]
    total_duration_seconds = sum(session_durations)
    average_duration_seconds = (
        total_duration_seconds / len(session_durations) if session_durations else None
    )

    active_session_rows = []
    for name, login_time in sorted(active_users.items(), key=lambda item: item[0].lower()):
        active_session_rows.append(
            {
                "name": name,
                "login_time": login_time.isoformat(timespec="seconds"),
                "duration_seconds": max(0, (datetime.now() - login_time).total_seconds()),
            }
        )

    snapshot = {
        "date": report_date.isoformat(),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_records": len(rows),
        "unique_users_seen": len(unique_users),
        "login_events_today": len(todays_logins),
        "logout_events_today": len(todays_logouts),
        "active_sessions": len(active_session_rows),
        "average_completed_session": _format_duration(average_duration_seconds),
        "longest_completed_session": None,
        "recent_logins": todays_logins[-5:],
        "active_users": active_session_rows,
    }

    if completed_sessions:
        longest = completed_sessions[0]
        snapshot["longest_completed_session"] = {
            "name": longest["name"],
            "duration": _format_duration(longest["duration_seconds"]),
        }

    return snapshot


def export_daily_report(csv_path, active_users, reports_dir, target_date=None):
    snapshot = build_daily_snapshot(csv_path, active_users, target_date=target_date)
    os.makedirs(reports_dir, exist_ok=True)

    report_date = snapshot["date"]
    json_path = os.path.join(reports_dir, f"attendance_report_{report_date}.json")
    text_path = os.path.join(reports_dir, f"attendance_report_{report_date}.txt")

    with open(json_path, "w", encoding="utf-8") as json_file:
        json.dump(snapshot, json_file, indent=2)

    report_lines = [
        f"Attendance report for {report_date}",
        f"Generated at: {snapshot['generated_at']}",
        f"Total records: {snapshot['total_records']}",
        f"Unique users seen: {snapshot['unique_users_seen']}",
        f"Login events today: {snapshot['login_events_today']}",
        f"Logout events today: {snapshot['logout_events_today']}",
        f"Active sessions: {snapshot['active_sessions']}",
        f"Average completed session: {snapshot['average_completed_session']}",
    ]

    if snapshot["longest_completed_session"]:
        longest = snapshot["longest_completed_session"]
        report_lines.append(
            f"Longest completed session: {longest['name']} ({longest['duration']})"
        )

    if snapshot["active_users"]:
        report_lines.append("")
        report_lines.append("Active users:")
        for user in snapshot["active_users"]:
            report_lines.append(
                f"- {user['name']} since {user['login_time']} ({_format_duration(user['duration_seconds'])})"
            )

    with open(text_path, "w", encoding="utf-8") as text_file:
        text_file.write("\n".join(report_lines) + "\n")

    return snapshot, json_path, text_path
