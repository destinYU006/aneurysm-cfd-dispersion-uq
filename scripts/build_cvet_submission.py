"""Build complete Springer SNAPP submission package for Cardiovascular Engineering and Technology (CVET)."""

from pathlib import Path
import re
import shutil
import sys
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
sys.path.insert(0, str(ROOT / "scripts"))
from build_aneurysm_docx import clean_for_word

RES_DIR = ROOT / "results" / "aneurysm_2015"
SUB_DIR = ROOT / "submission_CVET_Aneurysm"
FIG_DIR = SUB_DIR / "Figures"
SUB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

FULL_TITLE = (
    "Metric-Specific Effects of Parent-Artery Normalization in Intracranial Aneurysm Wall Shear Stress Predictions: "
    "A Two-Part Mixed-Effects and REML-Shapley Re-analysis of the 2015 International CFD Challenge"
)
SHORT_TITLE = "Metric-Specific Dispersion Decomposition of Aneurysm CFD"
KEYWORDS = (
    "intracranial aneurysm; computational fluid dynamics; wall shear stress; "
    "interlaboratory dispersion; mixed-effects modeling"
)


def _add_page_number(doc: Document) -> None:
    for sec in doc.sections:
        p = sec.footer.paragraphs[0]
        p.alignment = 1
        run = p.add_run()
        fld1 = OxmlElement("w:fldChar")
        fld1.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = "PAGE"
        fld2 = OxmlElement("w:fldChar")
        fld2.set(qn("w:fldCharType"), "end")
        run._r.append(fld1)
        run._r.append(instr)
        run._r.append(fld2)


def init_doc() -> Document:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
    _add_page_number(doc)
    return doc


def build_title_page() -> Path:
    doc = init_doc()
    doc.add_heading("Title Page", level=0)

    p = doc.add_paragraph()
    p.add_run("Article Type: ").bold = True
    p.add_run("Original Article")

    p = doc.add_paragraph()
    p.add_run("Full Title: ").bold = True
    p.add_run(FULL_TITLE)

    p = doc.add_paragraph()
    p.add_run("Running Title: ").bold = True
    p.add_run(SHORT_TITLE)

    doc.add_heading("Author Information", level=1)
    doc.add_paragraph("Dengtao Yu, Master of Science in Computational Fluid Dynamics")
    doc.add_paragraph("Affiliation: Independent Researcher, Shanghai, China")
    doc.add_paragraph("Corresponding Author Email: dengtaoyu15221450952@gmail.com")
    doc.add_paragraph("ORCID: https://orcid.org/0009-0000-6647-8371")

    doc.add_heading("Statements and Declarations", level=1)
    decls = [
        ("Funding: ", "This research was conducted independently by the author in a personal capacity using publicly available benchmark data, with no external funding and no use of employer resources."),
        ("Competing Interests: ", "The author declares no competing financial or non-financial interests."),
        ("Ethics Approval and Consent to Participate: ", "Not applicable. This study is a secondary statistical re-analysis of a publicly available, anonymized computational benchmark dataset."),
        ("Data Availability: ", "The underlying benchmark dataset is publicly available via Figshare (DOI: 10.6084/m9.figshare.6383516). All processed summary tables and analysis scripts generated in this study are archived in an anonymized OSF/Zenodo view-only archive for peer review ([URL to be inserted prior to submission]) and are available for editorial review."),
        ("Author Contributions: ", "D.Y.: Conceptualization, Methodology, Formal Analysis, Software, Visualization, Writing – Original Draft, Writing – Review & Editing."),
        ("Acknowledgments: ", "The author thanks the organizers and participating teams of the 2015 International Aneurysm CFD Challenge for making the benchmark dataset publicly available."),
    ]
    for k, v in decls:
        p = doc.add_paragraph()
        p.add_run(k).bold = True
        p.add_run(v)

    out = SUB_DIR / "Title_Page.docx"
    doc.save(out)
    return out


def build_cover_letter() -> Path:
    doc = init_doc()
    doc.add_paragraph("Date: 2026-12-15")
    doc.add_paragraph("To: Editor-in-Chief\nCardiovascular Engineering and Technology\nSpringer / Biomedical Engineering Society")
    doc.add_paragraph("Subject: Manuscript Submission – Original Article")
    doc.add_paragraph("Dear Editor-in-Chief,")

    paras = [
        (
            f'Please find enclosed our manuscript entitled "{FULL_TITLE}" for consideration as an Original Article '
            "in Cardiovascular Engineering and Technology."
        ),
        (
            "In 2018, Cardiovascular Engineering and Technology published the landmark 2015 International Aneurysm CFD Challenge "
            "(Valen-Sendstad et al., 2018; 9(4):544–564), which documented wide inter-team scatter in predicted aneurysm wall shear "
            "stress (WSS) and showed that parent-artery normalization reduces semi-interquartile dispersion below +-30%. However, "
            "the quantitative partition between latent between-submission variability and physical hemodynamic drivers, as well as "
            "the mechanical reason normalization fails to suppress all dispersion, remained unquantified."
        ),
        (
            "Using the public Challenge dataset (DOI: 10.6084/m9.figshare.6383516), we introduce a two-part Restricted Maximum "
            "Likelihood (REML) mixed-effects and exact 2^8 REML-Shapley framework accounting for base-team clustering (26 independent "
            "base teams across 28 submissions; Drop34 Part 1 m = 25, n = 134; Part 2 m = 24, n = 125) and all six endpoints. After "
            "isolating Team 34 (71.3x-739.1x self-reported vs. organizer discrepancy), paired base-team cluster bootstrapping (B = 1000) "
            "in Part 1 shows that normalization increases case-associated variance share in Sac AWSS* (7.06% to 24.67%, +17.61 pp, "
            "p < 0.002) and logit(Sac LSA*) (18.94% to 39.60%, +20.67 pp, p < 0.002) and improves case-ranking concordance (Kendall's W = "
            "0.349 to 0.600 and 0.404 to 0.642, both p < 0.002), whereas Sac MWSS* shows no significant gain (+2.25 pp, p = 0.438; "
            "W = 0.250 to 0.286, p = 0.582). In Part 2, conditional case-to-unexplained variance ratio improves significantly only for "
            "logit(Sac LSA*) (0.707 to 1.184, p = 0.04), not Sac AWSS* (p = 0.88) or Sac MWSS* (p = 0.16). Normalization attenuates "
            "parent-diameter scaling (p_F = 0.974 in Sac AWSS*), while inflow rate log(Q) (p_Holm,42 < 0.001 in AWSS*; 0.0056 in MWSS*; "
            "random-slope sensitivity p_Holm,6,RS <= 0.0025) and MCA outflow division (p_Holm,42 <= 0.014) remain associated with dispersion. "
            "Leave-One-Team-Out cross-validation indicates that the 8-factor model does not outperform a simple Case-only baseline "
            "for Sac AWSS* (R²_CV = -0.269 vs. 0.194) and Sac MWSS* (-0.086 vs. 0.062)."
        ),
        (
            "This study was conducted independently by the author in a personal capacity without institutional affiliation, external "
            "funding, or employer resources. We confirm that the manuscript is original, has not been published previously, and is not "
            "under consideration elsewhere. In accordance with Cardiovascular Engineering and Technology's single-blind peer-review "
            "policy, a separate Title Page and supplementary methods/diagnostics archive are included, and we wish to publish under the "
            "traditional subscription model."
        ),
        "Thank you for your time and consideration.",
    ]
    for text in paras:
        doc.add_paragraph(clean_for_word(text))

    doc.add_paragraph("Sincerely,\nDengtao Yu, Master of Science in Computational Fluid Dynamics\nIndependent Researcher, Shanghai, China\ndengtaoyu15221450952@gmail.com\nORCID: https://orcid.org/0009-0000-6647-8371")
    out = SUB_DIR / "Cover_Letter.docx"
    doc.save(out)
    return out


def build_blinded_manuscript() -> Path:
    md_text = (RES_DIR / "Manuscript_Aneurysm_UQ.md").read_text(encoding="utf-8")

    doc = init_doc()
    # Clear identifying core properties for double-blind review
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    doc.core_properties.title = FULL_TITLE
    doc.core_properties.comments = ""

    lines = md_text.splitlines()
    i = 0
    in_refs = False
    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "---":
            i += 1
            continue
        if line.startswith("# "):
            doc.add_heading(clean_for_word(line[2:]), level=0)
            p = doc.add_paragraph()
            p.add_run("Keywords: ").bold = True
            p.add_run(KEYWORDS)
        elif line.startswith("## "):
            heading = clean_for_word(line[3:])
            if heading == "References":
                doc.add_heading("Declarations", level=1)
                doc.add_paragraph("Funding: No funding was received for conducting this study.")
                doc.add_paragraph("Competing Interests: The author declares no competing financial or non-financial interests.")
                doc.add_paragraph("Ethics Approval: Not applicable (secondary analysis of public anonymized benchmark data).")
                doc.add_paragraph("Data and Code Availability: Source data are publicly archived on Figshare (DOI: 10.6084/m9.figshare.6383516). All processed summary tables and analysis scripts generated in this study are archived in an anonymized OSF/Zenodo view-only archive for peer review ([URL anonymized for review]) and are available for editorial review.")
                in_refs = True
            doc.add_heading(heading, level=1)
        elif line.startswith("### "):
            doc.add_heading(clean_for_word(line[4:]), level=2)
        elif line.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows = []
            for tl in tbl_lines:
                cells = [clean_for_word(c.strip()) for c in tl.strip("|").split("|")]
                if all(re.fullmatch(r":?-+:?", c) for c in cells):
                    continue
                rows.append(cells)
            if rows:
                t = doc.add_table(rows=len(rows), cols=len(rows[0]))
                t.style = "Table Grid"
                for r_idx, r_vals in enumerate(rows):
                    for c_idx, val in enumerate(r_vals):
                        t.cell(r_idx, c_idx).text = val
            continue
        else:
            clean = clean_for_word(line)
            if in_refs:
                clean = re.sub(r"^(\d+)\.\s+", r"[\1] ", clean)
            doc.add_paragraph(clean)
        i += 1

    doc.add_heading("Figures", level=1)
    captions = [
        ("Figure_1.png", "Fig. 1 Case-by-case inter-team dispersion across all five MCA aneurysm cases (C1–C5) in the Drop34 cohort (n = 27 for C1–C4; n = 26 for C5; whiskers extend to 1.5 x IQR on log10 scale in a, b; left y-axes in Pa, right y-axes dimensionless ratio), with +/-30% bands around normalized medians and excluded Team 34 overlaid as open red diamonds, for (a) sac-averaged WSS (AWSS vs. AWSS*), (b) sac-maximum WSS (MWSS vs. MWSS*), and (c) low shear area (LSA vs. LSA*)"),
        ("Figure_2.png", "Fig. 2 (a) Leave-One-Submission-Out total log-variance ratio (var_tot,-i / var_tot,full) across all six endpoints in Part 1 (blue) and Part 2 (green), isolating Team 34. (b) Self-reported vs. organizer-integrated Sac AWSS, illustrating Team 34's 71.3x–739.1x discrepancy. (c) Parent MCA Calculated WSS vs. organizer-integrated Sac MWSS, showing Team 34's lower-end parent WSS (3.34–4.60 Pa) paired with depressed sac MWSS"),
        ("Figure_3.png", "Fig. 3 (a) Part 1 unconditional REML variance components (without submission-level fixed covariates) in absolute log-variance (sigma^2) comparing Full (n = 139, m = 26), Drop34 (n = 134, m = 25), and Replace34_SelfRep (n = 139, m = 26) cohorts, with 95% base-team cluster-bootstrap CIs (B = 1000) on sigma_tot^2 for all 10 bars. (b) Part 2 exact 2^8 REML-Shapley descriptive variance partition (% of sigma_tot^2) across all six endpoints in Drop34 (n = 125, m = 24 base teams)"),
        ("Figure_4.png", "Fig. 4 (a) REML generalized least-squares slopes with 95% B = 1000 base-team cluster-bootstrap CIs across all five series for inflow rate log(Q) and parent diameter log(D) (elasticities) vs. MCA outflow division (per +1.0 fraction, right of dotted line). (b) Predictor significance (-log10 p_F from uniform random-intercept Satterthwaite Wald F-tests; bold denotes p_F < 0.05; dagger denotes p_Holm,42 < 0.05) across all six endpoints in Drop34 (n = 125, m = 24 base teams)"),
    ]
    for fname, cap in captions:
        doc.add_picture(str(RES_DIR / fname), width=Inches(6.3))
        doc.add_paragraph(clean_for_word(cap))

    out = SUB_DIR / "Main_Manuscript_Blinded.docx"
    doc.save(out)
    return out


def main():
    for idx in range(1, 5):
        shutil.copy2(RES_DIR / f"Figure_{idx}.png", FIG_DIR / f"Figure_{idx}.png")
        shutil.copy2(RES_DIR / f"Figure_{idx}.pdf", FIG_DIR / f"Figure_{idx}.pdf")
    tp = build_title_page()
    cl = build_cover_letter()
    mm = build_blinded_manuscript()
    print("Generated:", tp)
    print("Generated:", cl)
    print("Generated:", mm)


if __name__ == "__main__":
    main()
