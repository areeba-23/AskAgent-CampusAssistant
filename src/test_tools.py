from datetime import date

from src.tools import gpa_calculator, date_calculator

start_2025 = date(2025, 8, 18)
failed = 0


def check(name, got, expected):
    global failed
    if got == expected:
        print("PASS", name, "->", got)
    else:
        failed = failed + 1
        print("FAIL", name, "got", got, "expected", expected)


# the three GPA questions from the test set (Q19, Q20, Q21)
check("Q19 gpa", gpa_calculator([("A", 3), ("B+", 3), ("C", 4)])["gpa"], 3.0)
check("Q20 cgpa", gpa_calculator(old_cgpa=2.80, old_credits=60, sem_gpa=3.40, sem_credits=17)["cgpa"], 2.93)
check("Q21 sgpa", gpa_calculator([("A-", 3), ("B", 3), ("C+", 3), ("A", 1), ("C-", 3)])["gpa"], 2.77)
check("bad grade", "error" in gpa_calculator([("Z", 3)]), True)

check("Q25 cgpa", gpa_calculator(old_cgpa=1.80, old_credits=45, sem_gpa=2.30, sem_credits=15)["cgpa"], 1.93)

# the date questions (Q22, Q23, Q24)
q22 = date_calculator(date(2025, 12, 15), "withdraw", start_2025)
check("Q22 week", q22["week"], 18)
check("Q22 last day", q22["last_day"], "2025-12-14")
check("Q22 allowed", q22["allowed"], False)

q23 = date_calculator(date(2025, 8, 29), "add/drop", start_2025)
check("Q23 week", q23["week"], 2)
check("Q23 allowed", q23["allowed"], True)

q24 = date_calculator(date(2025, 11, 10), None, start_2025)
check("Q24 week", q24["week"], 13)

# edge cases
check("last day of week 17", date_calculator(date(2025, 12, 14), "withdraw", start_2025)["allowed"], True)
check("before semester", date_calculator(date(2025, 8, 1), None, start_2025)["week"], 0)
check("default start", date_calculator(date(2026, 8, 17))["week"], 1)

print("\nfailures:", failed)
