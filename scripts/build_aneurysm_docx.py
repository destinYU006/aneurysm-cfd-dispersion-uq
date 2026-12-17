"""Convert Manuscript_Aneurysm_UQ.md and Figures 1-4 into a formatted Word (.docx) manuscript."""

from pathlib import Path
import re
from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
OUT_DIR = ROOT / "results" / "aneurysm_2015"
md_path = OUT_DIR / "Manuscript_Aneurysm_UQ.md"
out_path = OUT_DIR / "Manuscript_Aneurysm_UQ.docx"


def clean_for_word(text: str) -> str:
    """Convert inline markdown/LaTeX math into clean Unicode typography for Word."""
    text = text.replace("**", "").replace("`", "")
    # Handle display equation line
    if text.startswith("$$") and text.endswith("$$"):
        text = text[2:-2].strip()
    replacements = [
        (r"\\mathbf\{X\}_S\s*\\hat\{\\boldsymbol\{\\beta\}\}_S", "X_S β_hat,S"),
        (r"\\mathbf\{X\}\\hat\{\\boldsymbol\{\\beta\}\}", "X β_hat"),
        (r"\\mathbf\{x\}_\{ij\}\^\\top\s*\\boldsymbol\{\\beta\}", "x_ij^T β"),
        (r"\\mathbf\{x\}_\{ij\}", "x_ij"),
        (r"\\hat\{\\boldsymbol\{\\beta\}\}_S", "β_hat,S"),
        (r"\\boldsymbol\{\\beta\}", "β"),
        (r"\\hat\{\\beta\}_\{\\log D\}", "β(log D)"),
        (r"\\hat\{\\beta\}_\{\\log Q\}", "β(log Q)"),
        (r"\\hat\{\\beta\}_\{\\text\{outdiv\}\}", "β(outdiv)"),
        (r"\\hat\{\\beta\}", "β"),
        (r"\\hat\{\\gamma\}", "γ"),
        (r"\\gamma", "γ"),
        (r"\\alpha_\{\\text\{case\}\(i\)\}", "α_case(i)"),
        (r"\\hat\{\\alpha\}_\{\\text\{case\}\}", "α_hat,case"),
        (r"\\sigma_\{\\text\{tot,full\}\}\^2", "σ_tot,full²"),
        (r"\\sigma_\{\\text\{fixed,full\}\}\^2", "σ_fixed,full²"),
        (r"\\sigma_\{\\text\{lab\}\|X,\\text\{full\}\}\^2", "σ_lab|X,full²"),
        (r"\\sigma_\{\\text\{resid\}\|X,\\text\{full\}\}\^2", "σ_resid|X,full²"),
        (r"\\sigma_\{\\text\{lab,cond\}\}\^2", "σ_lab,cond²"),
        (r"\\sigma_\{\\text\{resid,cond\}\}\^2", "σ_resid,cond²"),
        (r"\\text\{ICC\}_\{\\text\{tot\}\}", "ICC_tot"),
        (r"\\text\{ICC\}_\{\\text\{within\}\}", "ICC_within"),
        (r"\\sigma_\{\\text\{lab\}\|X\}\^2", "σ_lab|X²"),
        (r"\\sigma_\{\\text\{resid\}\|X\}\^2", "σ_resid|X²"),
        (r"\\sigma_\{\\text\{case\}\}\^2", "σ_case²"),
        (r"\\sigma_\{\\text\{lab\}\}\^2", "σ_lab²"),
        (r"\\sigma_\{\\text\{team\}\}\^2", "σ_team²"),
        (r"\\sigma_\{\\text\{resid\}\}\^2", "σ_resid²"),
        (r"\\sigma_\{\\text\{fixed\}\}\^2", "σ_fixed²"),
        (r"\\sigma_\{\\text\{tot\}\}\^2", "σ_tot²"),
        (r"\\Delta", "Δ"),
        (r"\\text\{ICC\}", "ICC"),
        (r"\\text\{SE\}", "SE"),
        (r"\\text\{LRT\}", "LRT"),
        (r"\\text\{parent\}", "parent"),
        (r"\\text\{sac\}", "sac"),
        (r"\\mathcal\{N\}", "N"),
        (r"\\mathrm\{Var\}", "Var"),
        (r"\\varepsilon_\{ij\}", "ε_ij"),
        (r"\\tau_\{\\text\{parent\}\}", "τ_parent"),
        (r"\\tau", "τ"),
        (r"\\mu", "μ"),
        (r"\\pi", "π"),
        (r"\\sim", "~"),
        (r"\\propto", "∝"),
        (r"\\pm", "±"),
        (r"\\in", "∈"),
        (r"\\dots", "..."),
        (r"\\chi\^2", "χ²"),
        (r"\\quad", "   "),
        (r"R_\{\\text\{full\}\}\^2", "R²_full"),
        (r"R\^2", "R²"),
        (r"p_\{\\text\{LRT\}\}", "p_LRT"),
        (r"p_F", "p_F"),
        (r"D\^\{-3\}", "D⁻³"),
        (r"Q\^1", "Q¹"),
        (r"2\^8", "2⁸"),
        (r"2\^6", "2⁶"),
        (r"y\^\+", "y⁺"),
        (r"<=", "≤"),
        (r">=", "≥"),
        (r"\+/-", "±"),
        (r"\+-", "±"),
    ]
    for pat, rep in replacements:
        text = re.sub(pat, rep, text)
    text = text.replace("$", "")
    # Clean remaining simple braces like _{ij} -> _ij
    text = re.sub(r"_\{([^{}]+)\}", r"_\1", text)
    text = re.sub(r"\^\{([^{}]+)\}", r"^\1", text)
    return text


def main():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "---":
            i += 1
            continue
        if line.startswith("# "):
            doc.add_heading(clean_for_word(line[2:]), level=0)
        elif line.startswith("## "):
            doc.add_heading(clean_for_word(line[3:]), level=1)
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
            doc.add_paragraph(clean_for_word(line))
        i += 1

    figures = [
        ("Figure_1.png", "Fig. 1 Case-by-case inter-team dispersion across all five MCA aneurysm cases (C1–C5) in the Drop34 cohort (n = 27 for C1–C4; n = 26 for C5; whiskers extend to 1.5 x IQR on log10 scale in a, b; left y-axes in Pa, right y-axes dimensionless ratio), with +/-30% bands around normalized medians and excluded Team 34 overlaid as open red diamonds, for (a) sac-averaged WSS (AWSS vs. AWSS*), (b) sac-maximum WSS (MWSS vs. MWSS*), and (c) low shear area (LSA vs. LSA*)"),
        ("Figure_2.png", "Fig. 2 (a) Leave-One-Submission-Out total log-variance ratio (var_tot,-i / var_tot,full) across all six endpoints in Part 1 (blue) and Part 2 (green), isolating Team 34. (b) Self-reported vs. organizer-integrated Sac AWSS, illustrating Team 34's 71.3x–739.1x discrepancy. (c) Parent MCA Calculated WSS vs. organizer-integrated Sac MWSS, showing Team 34's lower-end parent WSS (3.34–4.60 Pa) paired with depressed sac MWSS"),
        ("Figure_3.png", "Fig. 3 (a) Part 1 unconditional REML variance components (without submission-level fixed covariates) in absolute log-variance (sigma^2) comparing Full (n = 139, m = 26), Drop34 (n = 134, m = 25), and Replace34_SelfRep (n = 139, m = 26) cohorts, with 95% base-team cluster-bootstrap CIs (B = 1000) on sigma_tot^2 for all 10 bars. (b) Part 2 exact 2^8 REML-Shapley descriptive variance partition (% of sigma_tot^2) across all six endpoints in Drop34 (n = 125, m = 24 base teams)"),
        ("Figure_4.png", "Fig. 4 (a) REML generalized least-squares slopes with 95% B = 1000 base-team cluster-bootstrap CIs across all five series for inflow rate log(Q) and parent diameter log(D) (elasticities) vs. MCA outflow division (per +1.0 fraction, right of dotted line). (b) Predictor significance (-log10 p_F from uniform random-intercept Satterthwaite Wald F-tests; bold denotes p_F < 0.05; dagger denotes p_Holm,42 < 0.05) across all six endpoints in Drop34 (n = 125, m = 24 base teams)"),
    ]

    doc.add_heading("Figures", level=1)
    for fname, caption in figures:
        doc.add_picture(str(OUT_DIR / fname), width=Inches(6.4))
        doc.add_paragraph(caption)

    doc.save(out_path)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
