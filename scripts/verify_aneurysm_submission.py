"""Verify all statistical budget sums, manuscript checks, references, figures, and CVET anonymization."""

from pathlib import Path
import re
import pandas as pd
from docx import Document

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
RES_DIR = ROOT / "results" / "aneurysm_2015"
SUB_DIR = ROOT / "submission_CVET_Aneurysm"

# 1. Verify REML-Shapley budget sums == 100.00% +- 0.02% and abs_var == var_tot_full +- 1e-4 across all 6 endpoints
budget = pd.read_csv(RES_DIR / "revised_stage2_individual_shapley.csv")
sums = budget.groupby("target")["pct_of_total_var"].sum()
abs_sums = budget.groupby("target")["abs_var"].sum()
tot_vals = budget.groupby("target")["var_tot_full"].first()
print("REML-Shapley sums (%):", sums.to_dict())
assert len(sums) == 6, f"Expected 6 endpoints, got {len(sums)}"
for tgt, val in sums.items():
    assert abs(val - 100.0) <= 0.02, f"Sum mismatch for {tgt}: {val}"
    assert abs(abs_sums[tgt] - tot_vals[tgt]) <= 1e-4, f"Abs var sum mismatch for {tgt}: {abs_sums[tgt]} vs {tot_vals[tgt]}"

# 2. Verify Manuscript_Aneurysm_UQ.md checks
md_text = (RES_DIR / "Manuscript_Aneurysm_UQ.md").read_text(encoding="utf-8")
em_dash_count = md_text.count("\u2014")
print("Em-dash count in Manuscript_Aneurysm_UQ.md:", em_dash_count)
assert em_dash_count == 0, f"Found {em_dash_count} em-dashes!"

# Abstract word count
m_abs = re.search(r"## Abstract\s+(.*?)\n---", md_text, flags=re.S)
assert m_abs is not None, "Abstract block not found"
abs_words = len(re.findall(r"\S+", m_abs.group(1)))
print("Abstract word count:", abs_words)
assert abs_words <= 350, f"Abstract exceeds 350 words ({abs_words})"

# Main text vs References citation check ([1]..[20])
body, refs = md_text.split("## References", 1)
cited_nums = set()
for grp in re.findall(r"(?<!`)\[([0-9,\s–-]+)\](?!`)", body):
    # parse numbers and ranges like 1, 7–11, 16–18
    for part in grp.split(","):
        part = part.strip()
        if "–" in part or "-" in part:
            sep = "–" if "–" in part else "-"
            a, b = map(int, part.split(sep))
            cited_nums.update(range(a, b + 1))
        elif part.isdigit():
            cited_nums.add(int(part))
print("Cited reference numbers in body:", sorted(cited_nums))
assert cited_nums == set(range(1, 22)), f"Missing or extra citations: {set(range(1,22)) ^ cited_nums}"

ref_lines = [ln for ln in refs.strip().splitlines() if re.match(r"^\d+\.\s+", ln.strip())]
print("Numbered reference entries:", len(ref_lines))
assert len(ref_lines) == 21, f"Expected 21 references, got {len(ref_lines)}"

# Tables 1-3 and Figures 1-4 cited
for tbl in ["Table 1", "Table 2", "Table 3"]:
    assert tbl in body, f"{tbl} not cited in body"
for fig in ["Fig. 1", "Fig. 2", "Fig. 3", "Fig. 4"]:
    assert fig in body, f"{fig} not cited in body"

# 3. Verify Blinded Word doc & Figures
blind_doc = Document(SUB_DIR / "Main_Manuscript_Blinded.docx")
print("Blinded docx author:", repr(blind_doc.core_properties.author))
print("Blinded docx last_modified_by:", repr(blind_doc.core_properties.last_modified_by))
assert blind_doc.core_properties.author == ""
assert blind_doc.core_properties.last_modified_by == ""

# Verify no raw LaTeX dollar signs, backslashes, or em-dashes in Word manuscript paragraphs or table cells
all_doc_text = "\n".join(
    [p.text for p in blind_doc.paragraphs]
    + [cell.text for tbl in blind_doc.tables for row in tbl.rows for cell in row.cells]
)
assert "$" not in all_doc_text, "Found raw '$' in blinded Word doc!"
assert "\\" not in all_doc_text, "Found raw backslash in blinded Word doc!"
assert "\u2014" not in all_doc_text, "Found em-dash in blinded Word doc!"

# Verify zero forbidden over-claiming phrases across manuscript, report, and cover letter
cover_doc = Document(SUB_DIR / "Cover_Letter.docx")
cover_text = "\n".join(p.text for p in cover_doc.paragraphs)
assert "\u2014" not in cover_text, "Found em-dash in Cover_Letter.docx!"
report_text = (RES_DIR / "Aneurysm_2015_UQ_Report.md").read_text(encoding="utf-8")
assert "\u2014" not in report_text, "Found em-dash in Aneurysm_2015_UQ_Report.md!"

forbidden = [
    "zero-overfitting",
    "zero-simulation",
    "completely canceled",
    "closely mirror",
    "systematic bias",
    "non-parametric loto",
]
for label, txt in [
    ("Manuscript_Aneurysm_UQ.md", md_text),
    ("Aneurysm_2015_UQ_Report.md", report_text),
    ("Cover_Letter.docx", cover_text),
]:
    low = txt.lower()
    for phrase in forbidden:
        assert phrase not in low, f"Found forbidden phrase '{phrase}' in {label}!"

for idx in range(1, 5):
    src = RES_DIR / f"Figure_{idx}.png"
    dst = SUB_DIR / "Figures" / f"Figure_{idx}.png"
    assert src.exists() and dst.exists()
    assert src.stat().st_size == dst.stat().st_size, f"Size mismatch on Figure_{idx}.png"
    print(f"Figure_{idx}.png verified: {dst.stat().st_size} bytes")

print("ALL VERIFICATION CHECKS PASSED!")
