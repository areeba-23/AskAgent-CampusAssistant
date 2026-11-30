import csv
import re
import shutil

from pypdf import PdfReader

PDF = "data/raw/Student_Handbook_2026.pdf"
MAN = "data/manifest.csv"

# printed page numbers from the handbook's table of contents
PAGES = {
    "student_hb_conduct": "1-8",           # Code of Conduct
    "student_hb_academic": "9,17-22",      # academic pointer, migration, exam rules, semester rules
    "student_hb_financial": "10-14",       # fees, scholarships, loans
    "student_hb_other": "15-16,23-37",     # discipline, library, labs, societies, facilities
}
META = {
    "fee_structure": {"date": "2026-11-29"},
    "admissions_faq": {"date": "2026-11-30"},
    "scholarships": {"source": "https://nu.edu.pk/Admissions/Scholarship", "date": "2026-11-30"},
}

# find the PDF page that carries printed page number 1
offset = None
for i, page in enumerate(PdfReader(PDF).pages, 1):
    text = " ".join((page.extract_text() or "").split())
    if "inculcate in its students" in text:   # opening text of printed page 1
        offset = i - 1
        break
if offset is None:
    raise SystemExit("Could not find printed page 1 - tell me and we will do it by hand.")
print("PDF page = printed page +", offset)


def to_pdf_pages(spec):
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        lo = int(lo) + offset
        hi = int(hi) + offset if hi else lo
        out.append(f"{lo}-{hi}" if hi != lo else str(lo))
    return ",".join(out)


shutil.copy(MAN, "data/manifest.backup.csv")
rows = list(csv.DictReader(open(MAN, encoding="utf-8-sig")))
fields = list(rows[0].keys())
for r in rows:
    if r["doc_id"] in PAGES:
        r["pages"] = to_pdf_pages(PAGES[r["doc_id"]])
    r.update(META.get(r["doc_id"], {}))
with open(MAN, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print({r["doc_id"]: r["pages"] for r in rows if r["doc_id"] in PAGES})