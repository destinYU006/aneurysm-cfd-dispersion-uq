"""Build Chinese Word (.docx) translation of Main_Manuscript_Blinded.docx with embedded figures."""

from pathlib import Path
import re
import sys
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
sys.path.insert(0, str(ROOT / "scripts"))
from build_aneurysm_docx import clean_for_word

RES_DIR = ROOT / "results" / "aneurysm_2015"
SUB_DIR = ROOT / "submission_CVET_Aneurysm"
MD_CN = RES_DIR / "Manuscript_Aneurysm_UQ_CN.md"
OUT_CN = SUB_DIR / "Main_Manuscript_Blinded_CN.docx"

CN_TITLE = "颅内动脉瘤壁面切应力预测的跨提交离散度分解：2015 年国际 CFD 挑战赛的两阶段混合效应与 REML-Shapley 再分析"
CN_KEYWORDS = "颅内动脉瘤；计算流体力学；壁面切应力；跨实验室离散度；线性混合效应模型；Shapley 分解；ASME V&V 40"


def set_cn_font(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), "宋体")
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)


def main() -> None:
    md_text = MD_CN.read_text(encoding="utf-8")
    doc = Document()
    set_cn_font(doc)

    # Clear identifying metadata for double-blind consistency
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    doc.core_properties.title = CN_TITLE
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
            p.add_run("关键词：").bold = True
            p.add_run(CN_KEYWORDS)
        elif line.startswith("## "):
            heading = clean_for_word(line[3:])
            if heading == "参考文献":
                doc.add_heading("声明与伦理说明（Declarations）", level=1)
                doc.add_paragraph("资助声明（Funding）：本研究未接受任何外部资助。")
                doc.add_paragraph("利益冲突（Competing Interests）：作者声明不存在任何经济或非经济利益冲突。")
                doc.add_paragraph("伦理审批（Ethics Approval）：不适用（本研究为公开匿名化基准数据集的二次统计分析）。")
                doc.add_paragraph("数据与代码可用性（Data and Code Availability）：原始基准数据公开存档于 Figshare（DOI: 10.6084/m9.figshare.6383516）；本研究生成的汇总表与分析脚本将于文章录用后公开存档，并在审稿期间可供编辑部查验。")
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

    figures = [
        ("Figure_1.png", "图 1 Drop34 队列五个 MCA 动脉瘤病例（C1–C5）的团队间离散度逐例对比（C1–C4 n = 27；C5 n = 26；a, b 须长按 log10 尺度延伸至 1.5 × IQR，左纵轴为 Pa、右纵轴为无量纲比值），浅绿色标注 ±30% 区间，被剔除的 Team 34 以红色空心菱形显示：（a）AWSS vs. AWSS*；（b）MWSS vs. MWSS*；（c）LSA vs. LSA*"),
        ("Figure_2.png", "图 2（a）Part 1（蓝色）与 Part 2（绿色）全部六个终点的留一提交总对数方差比，明显隔离 Team 34。（b）自报与组织者积分 Sac AWSS 对比，显示 Team 34 存在 71.3x–739.1x 偏差。（c）母动脉 MCA Calculated WSS 与组织者积分 Sac MWSS 对比"),
        ("Figure_3.png", "图 3（a）Part 1 无条件 REML 方差分量（不含提交层面固定协变量，单位 σ²），对比 Full（n = 139, m = 26）、Drop34（n = 134, m = 25）与 Replace34_SelfRep（n = 139, m = 26），全部 10 根柱均附基础团队 B = 1000 聚类自助法 95% CI。（b）Drop34 队列（n = 125, m = 24 基础团队）全部六个终点的 Part 2 精确 2^8 REML-Shapley 描述性方差拆分"),
        ("Figure_4.png", "图 4（a）全部五条序列采用 B = 1000 基础团队聚类自助法 95% CI 的 REML GLS 斜率。（b）Drop34 队列（n = 125, m = 24 基础团队）统一随机截距模型 Satterthwaite Wald F 检验显著性热图（-log10 p_F；粗体 p_F < 0.05；† p_Holm,42 < 0.05）"),
    ]

    doc.add_heading("附图与图题（Figures & Captions）", level=1)
    for fname, cap in figures:
        doc.add_picture(str(RES_DIR / fname), width=Inches(6.3))
        doc.add_paragraph(cap)

    doc.save(OUT_CN)

    # Sanity check: zero raw '$', zero '\', blank author
    d_chk = Document(OUT_CN)
    all_txt = "\n".join(
        [p.text for p in d_chk.paragraphs]
        + [c.text for tb in d_chk.tables for rw in tb.rows for c in rw.cells]
    )
    assert "$" not in all_txt, "Found raw '$' in Chinese Word doc!"
    assert "\\" not in all_txt, "Found raw '\\' in Chinese Word doc!"
    assert d_chk.core_properties.author == ""
    print("Saved & verified:", OUT_CN)


if __name__ == "__main__":
    main()
