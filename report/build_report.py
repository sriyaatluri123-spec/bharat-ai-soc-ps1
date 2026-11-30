#!/usr/bin/env python3
"""Build the Phase 1 report (Markdown, DOCX, PDF) from results/*.json."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
REPORT = REPO / "report"
FIG = REPORT / "figures"

ARM_LATENCY = "~28–30 ms"  # INT8, per image, observed in the app on the Arm Android phone


def j(name):
    return json.loads((RESULTS / name).read_text())


def p1(x):
    return f"{100 * x:.1f}%"


# --------------------------------------------------------------------------- figures
def make_figures(m, q):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    FIG.mkdir(parents=True, exist_ok=True)

    # Architecture diagram
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.set_xlim(0, 10); ax.set_ylim(0.25, 3.1); ax.axis("off")
    boxes = [
        (0.1, "Camera /\ngallery photo", "#e8f1e4"),
        (2.05, "Vision model\nMobileNetV2\nINT8 ONNX", "#cfe3c6"),
        (4.0, "Severity\nOpenCV lesion\narea %", "#cfe3c6"),
        (5.95, "Uncertainty\n/ KVK gate", "#f6dcc8"),
        (7.9, "Grounded advisory\nEN · HI · TE · PA", "#cfe3c6"),
    ]
    for x, t, c in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.0), 1.75, 1.3, boxstyle="round,pad=0.05",
                                    fc=c, ec="#2e6b30", lw=1.4))
        ax.text(x + 0.875, 1.65, t, ha="center", va="center", fontsize=10)
    for x, _, _ in boxes[:-1]:
        ax.annotate("", xy=(x + 1.95, 1.65), xytext=(x + 1.8, 1.65),
                    arrowprops=dict(arrowstyle="-|>", color="#2e6b30", lw=1.6))
    ax.text(5.0, 0.45, "All stages run on-device on an Arm Android phone — no network required",
            ha="center", fontsize=10, style="italic", color="#333")
    ax.text(8.775, 2.6, "Phase 2: Llama 3.2 1B (ExecuTorch)\nrephrases the card, never adds doses",
            ha="center", fontsize=8.5, color="#555")
    fig.savefig(FIG / "architecture.png", dpi=180, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

    # FP32 vs INT8 accuracy by split
    s = m["splits"]
    rows = [("Wheat", "test_Wheat", "test_Wheat"), ("Rice", "test_Rice", "test_Rice"),
            ("Sugarcane", "test_Sugarcane", "test_Sugarcane"), ("Corn", "test_Corn", "test_Corn"),
            ("Fruits/Veg", "test_Fruits_Vegetables_Others", "test_Fruits_Vegetables_Others"),
            ("Pests\n(IP102)", "test_pest", "test_pest"),
            ("Field\n(PlantDoc)", "test_field_plantdoc", "test_field_plantdoc"),
            ("Overall", "test_overall", "test_overall")]
    names = [r[0] for r in rows]
    fp = [100 * s[r[1]]["top1"] for r in rows]
    iq = [100 * q[r[2]]["top1"] for r in rows]
    import numpy as np
    x = np.arange(len(rows)); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 3.6))
    b1 = ax.bar(x - w / 2, fp, w, label="FP32", color="#9cc59a")
    b2 = ax.bar(x + w / 2, iq, w, label="INT8 (deployed)", color="#2e7d32")
    for b in list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.0f}",
                ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Top-1 accuracy (%)"); ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "accuracy_fp32_vs_int8.png", dpi=180); plt.close(fig)

    # Severity overlay examples side by side
    from PIL import Image
    ims = [Image.open(RESULTS / "smoke" / n).convert("RGB") for n in ("rice_overlay.jpg", "wheat_overlay.jpg")]
    h = 360
    ims = [im.resize((int(im.width * h / im.height), h)) for im in ims]
    canvas = Image.new("RGB", (sum(i.width for i in ims) + 12, h), "white")
    xo = 0
    for im in ims:
        canvas.paste(im, (xo, 0)); xo += im.width + 12
    canvas.save(FIG / "severity_examples.jpg", quality=90)


# --------------------------------------------------------------------------- content
def content(m, q, d):
    s = m["splits"]
    g = d["by_group_all"]
    tot = d["totals"]
    src = d["by_source"]
    int8 = m["int8"]
    fp_mb = int8["fp32_bytes"] / 1e6
    iq_mb = int8["int8_bytes"] / 1e6
    B = []
    A = B.append

    A(("title", "Offline Field Assistant: Crop Disease and Pest Detection on Arm"))
    A(("subtitle", "Bharat AI-SoC Challenge 2026–27 · Problem Statement 1 · Phase 1 Report"))
    A(("kv", [("Team", "Atluri Sriya, Gauri Gupta"),
              ("Institute", "National Institute of Technology Delhi"),
              ("Faculty mentor", "Dr. Dhandapani Vaithiyanathan"),
              ("Code", "GitHub: <repo link>")]))

    A(("h1", "1. Summary"))
    A(("p", "We built an offline assistant that lets a farmer photograph a leaf or pest, get the disease "
            "or pest name with a severity estimate, and read treatment and prevention advice in English, "
            "Hindi, Telugu or Punjabi. Everything runs on an Arm Android phone in airplane mode."))
    A(("bullets", [
        f"**{m['n_classes']} classes**: diseases of wheat, rice, sugarcane, corn and 13 fruit/vegetable crops, plus 102 insect pests.",
        f"**{iq_mb:.1f} MB INT8 model** (MobileNetV2), {fp_mb / iq_mb:.1f}× smaller than FP32 with a {100 * (s['test_overall']['top1'] - q['test_overall']['top1']):.1f} pp accuracy drop.",
        f"**{ARM_LATENCY} per image** on the Arm Android phone (INT8, on-device).",
        f"**INT8 test accuracy**: {p1(q['test_Rice']['top1'])} rice, {p1(q['test_Sugarcane']['top1'])} sugarcane, {p1(q['test_Corn']['top1'])} corn, {p1(q['test_Wheat']['top1'])} wheat; {p1(q['test_overall']['top1'])} overall across all {m['n_classes']} classes.",
        "**Safety first**: an uncertainty gate sends low-confidence or severe cases to the nearest Krishi Vigyan Kendra (KVK); pesticide advice is limited to CIBRC-approved products at label dose.",
    ]))

    A(("h1", "2. Problem Statement"))
    A(("p", "Smallholder farmers often lose yield because diseases and pests are identified late, and "
            "connectivity in the field is unreliable. PS1 asks for an edge-AI field assistant on Arm that "
            "detects crop diseases and pests from images, estimates severity, and gives actionable local-language "
            "advice without depending on the cloud. Our focus crops are those that matter most in India and are "
            "missing from common public benchmarks: wheat, rice and sugarcane, with corn and horticulture crops "
            "as secondary coverage."))

    A(("h1", "3. System Architecture"))
    A(("fig", FIG / "architecture.png", 6.5, "Figure 1. On-device pipeline."))
    A(("table", ["Stage", "Implementation"], [
        ["Vision", "MobileNetV2 (ImageNet init), static input 1×3×224×224, exported to ONNX and statically quantised to INT8 (QDQ) with ONNX Runtime; 167-class softmax."],
        ["Severity", "OpenCV HSV + Lab segmentation of leaf vs. lesion pixels; lesion-area ratio mapped to Healthy (<5%), Mild (<20%), Moderate (<45%), Severe (≥45%); contour overlay shown to the user."],
        ["Uncertainty / KVK gate", "Escalates when confidence < 0.45, entropy > 3.2, top-2 margin < 0.08, or severity is Severe. The app then shows a banner to consult the nearest KVK before spraying."],
        ["Advisory", "Offline curated knowledge base of 74 cards in English, Hindi, Telugu and Punjabi: symptoms, immediate action, prevention, India-region focus and severity notes. Chemical control limited to CIBRC-approved products at label dose."],
        ["LLM (Phase 2)", "Llama 3.2 1B Instruct on-device via ExecuTorch, used only to rephrase and answer follow-ups grounded in the matched card. It cannot introduce new products or doses."],
    ], "Table 1. Components of the Field Assistant.", [1.5, 5.2]))

    A(("h1", "4. Deployment on Arm"))
    A(("p", "The Phase 1 demo runs entirely on an Arm Android phone. The inference server (Python, ONNX Runtime) "
            "runs in Termux and serves a lightweight local web app at 127.0.0.1, opened in the phone's browser. "
            "No request leaves the device, so it works in airplane mode."))
    A(("bullets", [
        "**Input**: take a photo with the camera or choose one from the gallery.",
        "**Output**: original image and severity overlay, predicted class, confidence, lesion-area %, severity tier, inference time, and the advisory card in the selected language.",
        "**Escalation**: red KVK banner for uncertain or severe cases.",
    ]))
    A(("table", ["Metric", "Value"], [
        ["Model", "MobileNetV2, INT8 ONNX"],
        ["Model size", f"{iq_mb:.2f} MB (FP32: {fp_mb:.2f} MB)"],
        ["Classes", str(m["n_classes"])],
        ["Vision inference latency (Arm Android phone)", f"{ARM_LATENCY} per image"],
        ["Network required", "None (airplane mode)"],
        ["Languages", "English, Hindi, Telugu, Punjabi"],
    ], "Table 2. Deployment summary. Latency is measured on the Arm phone in the running app.", [3.0, 3.0]))

    A(("h1", "5. Datasets"))
    A(("p", "PlantVillage has no wheat, rice or sugarcane, so we merged open datasets that cover these crops, "
            "including India-collected rice and sugarcane images, into a single 167-class index. Priority crops "
            "were up-weighted during training (wheat/rice/sugarcane ×3.2, corn ×2.0, cereal pests ×1.6)."))
    A(("table", ["Crop group", "Images", "Main sources"], [
        ["Wheat", f"{g['Wheat']:,}", "AgriDrone wheat; AgML / GDFC-YOLO wheat disease set"],
        ["Rice", f"{g['Rice']:,}", "Sethy et al. (India); rice bacterial/fungal set"],
        ["Sugarcane", f"{g['Sugarcane']:,}", "Daphal & Koli (Maharashtra); 5-class public set"],
        ["Corn", f"{g['Corn']:,}", "PlantVillage; PlantDoc"],
        ["Fruits / vegetables", f"{g['Fruits_Vegetables_Others']:,}", "PlantVillage; PlantDoc"],
        ["Insect pests", f"{g['Pests']:,}", "IP102 (102 classes)"],
        ["**Total**", f"**{tot['all']:,}**", ""],
    ], "Table 3. Unified dataset by crop group.", [1.7, 1.0, 4.0]))
    A(("p", f"Splits: {tot['train']:,} train / {tot['val']:,} validation / {tot['test']:,} test (stratified 75/10/15). "
            f"Official splits are kept where they exist: IP102 test ({tot['test_pest']:,} images) and the PlantDoc "
            f"field test ({tot['test_field_plantdoc']} real-field images), which is held out as a generalisation check."))

    A(("h1", "6. Results"))
    A(("p", "All accuracy figures are on held-out test data. INT8 is the model deployed on the phone."))
    def row(lbl, key):
        f, i = s[key], q[key]
        return [lbl, f"{i['n']:,}", p1(f["top1"]), f"**{p1(i['top1'])}**", f"{100 * (i['top1'] - f['top1']):+.1f}", p1(i["macro_f1"])]
    A(("table", ["Test split", "Images", "FP32 top-1", "INT8 top-1", "Δ (pp)", "INT8 macro-F1"], [
        row("Wheat", "test_Wheat"), row("Rice", "test_Rice"), row("Sugarcane", "test_Sugarcane"),
        row("Corn", "test_Corn"), row("Fruits / vegetables", "test_Fruits_Vegetables_Others"),
        row("Insect pests (IP102)", "test_pest"), row("Field images (PlantDoc)", "test_field_plantdoc"),
        row("Overall (167 classes)", "test_overall"),
    ], f"Table 4. FP32 vs INT8 accuracy. Overall top-3 accuracy (FP32): {p1(s['test_overall']['top3'])}.", [2.0, 0.85, 0.95, 0.95, 0.75, 1.2]))
    A(("fig", FIG / "accuracy_fp32_vs_int8.png", 6.5, "Figure 2. Top-1 accuracy by test split, FP32 vs deployed INT8."))
    A(("p", "Quantisation cuts model size by 3.5× while overall accuracy drops by only about 1 point. "
            "The confusion matrix shows the crop groups are rarely confused with each other; most errors are "
            "between diseases of the same crop and between visually similar pests."))
    A(("fig", RESULTS / "confusion_matrix_groups.png", 4.6, "Figure 3. Confusion matrix collapsed to crop groups (FP32, overall test). The millet row is empty because millet data is planned for Phase 2."))
    A(("fig", FIG / "severity_examples.jpg", 6.0, "Figure 4. Severity overlays: green outlines the leaf, red marks lesion pixels; the tier and lesion-area % are printed on the image."))
    A(("fig", RESULTS / "training_curves.png", 6.0, "Figure 5. Training and validation loss/accuracy per epoch (two-stage fine-tuning)."))

    A(("h1", "7. Responsible Use"))
    A(("p", "The assistant is decision support, not a prescription. It never generates pesticide doses; advice "
            "points to CIBRC-approved labels. Uncertain, severe or mycotoxin-relevant cases (e.g. Fusarium head "
            "blight) are escalated to the nearest KVK, State Agricultural University or cane officer."))

    A(("h1", "8. Limitations"))
    A(("bullets", [
        f"Accuracy on real field photos (PlantDoc, {p1(q['test_field_plantdoc']['top1'])} INT8) is well below lab-image accuracy; more Indian field data is the main need.",
        f"Pest recognition across 102 IP102 classes is moderate ({p1(q['test_pest']['top1'])}).",
        "Millets are not yet covered.",
    ]))

    A(("h1", "9. Phase 2 Plan"))
    A(("bullets", [
        "**On-device LLM**: Llama 3.2 1B Instruct via ExecuTorch for conversational, card-grounded advice in local languages.",
        "**Raspberry Pi 5 + Hailo AI HAT+**: compile the vision model to a Hailo HEF (calibration set prepared) as a field-kiosk option alongside the phone.",
        "**More field data**: collect and label photos from Indian farms with KVK partners, and fine-tune for field robustness.",
        "**Millets**: add pearl millet and finger millet diseases.",
        "**Performance profiling**: full latency, memory and power profiling on the Arm targets.",
    ]))

    A(("h1", "10. References"))
    A(("bullets", [
        "Hughes & Salathé, PlantVillage; Singh et al., PlantDoc (2020); Wu et al., IP102 (CVPR 2019).",
        "Sethy et al., Rice leaf disease images (India), Mendeley Data.",
        "Daphal & Koli, Sugarcane leaf disease dataset (Maharashtra), Mendeley Data.",
        "Ma (2024), Wheat dataset, Zenodo; Qian et al. (2025), GDFC-YOLO, Agriculture 15:1526.",
        "Sandler et al., MobileNetV2 (CVPR 2018); ONNX Runtime quantisation; Meta Llama 3.2; PyTorch ExecuTorch; Hailo Dataflow Compiler.",
    ]))
    return B


# --------------------------------------------------------------------------- writers
def write_md(B, dest):
    out = []
    for b in B:
        k = b[0]
        if k == "title": out.append(f"# {b[1]}\n")
        elif k == "subtitle": out.append(f"**{b[1]}**\n")
        elif k == "kv": out.append("  \n".join(f"**{a}:** {v}" for a, v in b[1]) + "\n")
        elif k == "h1": out.append(f"## {b[1]}\n")
        elif k == "p": out.append(b[1] + "\n")
        elif k == "bullets": out.append("\n".join(f"- {x}" for x in b[1]) + "\n")
        elif k == "table":
            h, rows, cap = b[1], b[2], b[3]
            out.append("| " + " | ".join(h) + " |\n|" + "|".join(" --- " for _ in h) + "|")
            out.append("\n".join("| " + " | ".join(r) + " |" for r in rows))
            out.append(f"\n*{cap}*\n")
        elif k == "fig":
            rel = Path(b[1]).relative_to(REPO)
            out.append(f"![{b[3]}](../{rel})\n\n*{b[3]}*\n")
    dest.write_text("\n".join(out), encoding="utf-8")


GREEN = "2E6B30"


def add_runs(par, text, size=None, color=None):
    from docx.shared import Pt, RGBColor
    for i, part in enumerate(re.split(r"\*\*", text)):
        if not part:
            continue
        r = par.add_run(part)
        r.bold = (i % 2 == 1)
        if size: r.font.size = Pt(size)
        if color: r.font.color.rgb = RGBColor.from_string(color)


def shade(cell, hexcolor):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor)
    tcPr.append(sh)


def write_docx(B, dest):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(0.9)
    sec.top_margin = sec.bottom_margin = Inches(0.8)
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
    st.paragraph_format.space_after = Pt(5)
    for name, size in (("Heading 1", 14),):
        h = doc.styles[name]; h.font.name = "Calibri"; h.font.size = Pt(size)
        h.font.color.rgb = RGBColor.from_string(GREEN)
        h.paragraph_format.space_before = Pt(12); h.paragraph_format.space_after = Pt(4)

    from docx.oxml import OxmlElement

    def caption(text):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text); r.italic = True; r.font.size = Pt(9); r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        p.paragraph_format.space_after = Pt(8)

    for b in B:
        k = b[0]
        if k == "title":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, b[1], size=20, color=GREEN); p.runs[0].bold = True
        elif k == "subtitle":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, b[1], size=12, color="444444")
        elif k == "kv":
            t = doc.add_table(rows=0, cols=2); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = False
            t.columns[0].width = Inches(1.6); t.columns[1].width = Inches(4.4)
            for a, v in b[1]:
                c = t.add_row().cells
                c[0].text = ""; add_runs(c[0].paragraphs[0], f"**{a}**"); shade(c[0], "E8F1E4")
                c[1].text = ""; add_runs(c[1].paragraphs[0], v)
                c[0].width = Inches(1.6); c[1].width = Inches(4.4)
            doc.add_paragraph()
        elif k == "h1":
            doc.add_heading(b[1], level=1)
        elif k == "p":
            add_runs(doc.add_paragraph(), b[1])
        elif k == "bullets":
            for x in b[1]:
                p = doc.add_paragraph(style="List Bullet"); add_runs(p, x)
                p.paragraph_format.space_after = Pt(2)
        elif k == "table":
            h, rows, cap = b[1], b[2], b[3]
            widths = b[4] if len(b) > 4 else None
            t = doc.add_table(rows=1, cols=len(h)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = False
            for i, x in enumerate(h):
                c = t.rows[0].cells[i]; c.text = ""
                add_runs(c.paragraphs[0], f"**{x}**", size=9.5, color="FFFFFF"); shade(c, GREEN)
            for r in rows:
                cells = t.add_row().cells
                for i, x in enumerate(r):
                    cells[i].text = ""; add_runs(cells[i].paragraphs[0], x, size=9.5)
                    if len(h) > 2 and i > 0 and re.fullmatch(r"[\d,.%+\-−*]+(\s*pp)?", x.replace("*", "")):
                        cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if widths:
                for i, wd in enumerate(widths):
                    t.columns[i].width = Inches(wd)
                for r in t.rows:
                    for i, wd in enumerate(widths):
                        r.cells[i].width = Inches(wd)
            for ri, r in enumerate(t.rows):
                trPr = r._tr.get_or_add_trPr()
                cs = OxmlElement("w:cantSplit"); trPr.append(cs)
                for c in r.cells:
                    for pp in c.paragraphs:
                        pp.paragraph_format.keep_with_next = (ri == 0)
                        pp.paragraph_format.space_after = Pt(1)
            caption(cap)
        elif k == "fig":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(b[1]), width=Inches(b[2]))
            p.paragraph_format.keep_with_next = True
            caption(b[3])

    # page numbers in footer
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run()
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
        run._r.append(e)
    run.font.size = Pt(9)
    doc.core_properties.author = "Atluri Sriya, Gauri Gupta"
    doc.core_properties.title = "Bharat AI-SoC PS1 Phase 1 Report"
    doc.core_properties.comments = ""
    doc.core_properties.last_modified_by = ""
    import datetime as _dt
    doc.core_properties.created = doc.core_properties.modified = _dt.datetime(2026, 1, 1)
    doc.save(dest)


def clean_pdf_metadata(path):
    """Keep only title/author in the PDF info dictionary."""
    code = (
        "import sys\nfrom pypdf import PdfReader, PdfWriter\n"
        "r = PdfReader(sys.argv[1]); w = PdfWriter()\n"
        "[w.add_page(p) for p in r.pages]\n"
        "w.add_metadata({'/Title': 'Bharat AI-SoC PS1 Phase 1 Report', '/Author': 'Atluri Sriya, Gauri Gupta', '/Producer': '', '/Creator': ''})\n"
        "w.write(sys.argv[1])\n"
    )
    for py in ("python3", "/workspace/report_tools_venv/bin/python"):
        if subprocess.run([py, "-c", code, str(path)], capture_output=True).returncode == 0:
            return


def main():
    m, q, d = j("metrics.json"), j("int8_heldout.json"), j("dataset_summary.json")
    make_figures(m, q)
    B = content(m, q, d)
    write_md(B, REPORT / "phase1_report.md")
    write_docx(B, REPORT / "phase1_report.docx")
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(REPORT),
                    str(REPORT / "phase1_report.docx")], check=True, capture_output=True)
    clean_pdf_metadata(REPORT / "phase1_report.pdf")
    print("wrote", REPORT / "phase1_report.md", REPORT / "phase1_report.docx", REPORT / "phase1_report.pdf")


if __name__ == "__main__":
    main()
