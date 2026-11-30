import csv
import os
import shutil

MAN, RAW = "data/manifest.csv", "data/raw"
TODAY = "2026-11-30"
# doc_id, title, source, date, file, pages
NEW = [
    ("academic_calendar", "FAST-NUCES Academic Calendar (Spring and Fall 2025)", "https://www.nu.edu.pk/Student/Calender", "2025-02-19", "academic_calendar.html", ""),
    ("nu_grading", "FAST-NUCES Grading page", "https://nu.edu.pk/Student/Grading", TODAY, "nu_grading.html", ""),
    ("nu_conduct", "FAST-NUCES Code of Conduct page", "https://nu.edu.pk/Student/Conduct", TODAY, "nu_conduct.html", ""),
    ("nu_financial_rules", "FAST-NUCES Financial Assistance Rules page", "https://nu.edu.pk/Student/FinancialRules", TODAY, "nu_financial_rules.html", ""),
    ("nu_eligibility", "FAST-NUCES Admission Eligibility Criteria", "https://nu.edu.pk/Admissions/EligibilityCriteria", TODAY, "nu_eligibility.html", ""),
    ("nu_admission_schedule", "FAST-NUCES Admission Schedule", "https://nu.edu.pk/Admissions/Schedule", TODAY, "nu_admission_schedule.html", ""),
    ("nu_how_to_apply", "FAST-NUCES How To Apply", "https://nu.edu.pk/Admissions/HowToApply", TODAY, "nu_how_to_apply.html", ""),
    ("nu_test_pattern", "FAST-NUCES Admission Test Pattern", "https://nu.edu.pk/Admissions/TestPattern", TODAY, "nu_test_pattern.html", ""),
    ("hec_disability", "HEC Policy for Students with Disabilities", "https://www.hec.gov.pk/english/policies/Pages/Policy.aspx", TODAY, "hec_disability_policy.pdf", ""),
    ("hec_harassment", "HEC Policy on Protection against Harassment", "https://www.hec.gov.pk/english/policies/Pages/default.aspx", TODAY, "hec_harassment_policy.pdf", ""),
    ("hec_drug_tobacco", "HEC Policy on Drug and Tobacco Abuse", "https://www.hec.gov.pk/english/policies/Pages/default.aspx", TODAY, "hec_drug_tobacco_policy.pdf", ""),
]
DROP = {"calendar_fall_2026", "calendar_spring_2027"}   # these PDFs do not exist publicly

shutil.copy(MAN, "data/manifest.backup2.csv")
rows = list(csv.DictReader(open(MAN, encoding="utf-8-sig")))
fields = list(rows[0].keys())
rows = [r for r in rows if r["doc_id"] not in DROP]
have = {r["doc_id"] for r in rows}
for doc_id, title, source, date, file, pages in NEW:
    if doc_id in have:
        continue
    if os.path.exists(os.path.join(RAW, file)):
        rows.append(dict(zip(fields, [doc_id, title, source, date, file, pages])))
        print("added  ", doc_id)
    else:
        print("no file", file)
with open(MAN, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)