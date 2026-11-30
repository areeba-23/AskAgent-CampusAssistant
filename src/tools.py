from datetime import date, timedelta

GRADE_POINTS = {
    "A": 4.00, "A-": 3.67,
    "B+": 3.33, "B": 3.00, "B-": 2.67,
    "C+": 2.33, "C": 2.00, "C-": 1.67,
    "D+": 1.33, "D": 1.00,
    "F": 0.00,
}

DEFAULT_START = date(2026, 8, 17)   # Fall 2026 classes start on this Monday
ADD_DROP_LAST_WEEK = 2
WITHDRAW_LAST_WEEK = 17


def gpa_calculator(courses=None, old_cgpa=None, old_credits=0, sem_gpa=None, sem_credits=0):
    """courses is a list of (grade, credit_hours), for example [("A", 3), ("B+", 3)].
    If the semester GPA is already known, give sem_gpa and sem_credits instead.
    If old_cgpa and old_credits are given, the new CGPA is worked out too."""
    total_points = 0
    total_credits = 0

    for grade, credits in courses or []:
        grade = grade.strip().upper()
        if grade not in GRADE_POINTS:
            return {"error": f"Unknown grade: {grade}"}
        total_points = total_points + GRADE_POINTS[grade] * credits
        total_credits = total_credits + credits

    if sem_gpa is not None:
        total_points = total_points + sem_gpa * sem_credits
        total_credits = total_credits + sem_credits

    if total_credits == 0:
        return {"error": "No credit hours given"}

    result = {"gpa": round(total_points / total_credits, 2), "credits": total_credits}

    if old_cgpa is not None:
        all_points = old_cgpa * old_credits + total_points
        all_credits = old_credits + total_credits
        result["cgpa"] = round(all_points / all_credits, 2)
        result["total_credits"] = all_credits

    return result


def get_week(start_date, day):
    """Week 1 starts on start_date. Returns 0 if the day is before the semester."""
    days_passed = (day - start_date).days
    if days_passed < 0:
        return 0
    return days_passed // 7 + 1


def date_calculator(day, action=None, start_date=DEFAULT_START):
    """Maps a date to its semester week. action can be "add/drop" or "withdraw"."""
    week = get_week(start_date, day)
    result = {"date": day.isoformat(), "start_date": start_date.isoformat(), "week": week}

    if week == 0:
        result["message"] = f"{day} is before the semester starts on {start_date}."
        return result

    if action is None:
        result["message"] = f"{day} is in week {week} of the semester."
        return result

    if action == "add/drop":
        last_week = ADD_DROP_LAST_WEEK
    elif action == "withdraw":
        last_week = WITHDRAW_LAST_WEEK
    else:
        return {"error": f"Unknown action: {action}"}

    last_day = start_date + timedelta(weeks=last_week) - timedelta(days=1)
    allowed = day <= last_day
    result["action"] = action
    result["last_day"] = last_day.isoformat()
    result["allowed"] = allowed

    if allowed:
        result["message"] = (f"Yes. {day} is in week {week}, and {action} is open until "
                             f"the end of week {last_week} ({last_day}).")
    else:
        late_days = (day - last_day).days
        result["message"] = (f"No. {action} closed at the end of week {last_week} ({last_day}), "
                             f"so {day} is {late_days} day(s) late.")
    return result
