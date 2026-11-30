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
REPO_URL = "https://github.com/sriyaatluri123-spec/bharat-ai-soc-ps1"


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
    sc = j("split_composition.json")
    h = m["history"]
    B = []
    A = B.append

    A(("title", "Offline Field Assistant: Crop Disease and Pest Detection on Arm"))
    A(("subtitle", "Bharat AI-SoC Challenge 2026–27 · Problem Statement 1 · Phase 1 Report"))
    A(("kv", [("Team", "Atluri Sriya, Gauri Gupta"),
              ("Institute", "National Institute of Technology Delhi"),
              ("Faculty mentor", "Dr. Dhandapani Vaithiyanathan"),
              ("Code", f"GitHub: {REPO_URL}")]))

    A(("h1", "1. Summary"))
    A(("p", "We built an offline Field Assistant that lets a farmer photograph a leaf or pest, "
            "get the disease or pest name with a severity estimate, and read treatment and prevention "
            "advice in English, Hindi, Telugu or Punjabi. The Phase 1 system runs entirely on an "
            "Arm Android phone, including in airplane mode, with no cloud calls."))
    A(("bullets", [
        f"**{m['n_classes']} classes**: diseases of wheat, rice, sugarcane, corn and 13 fruit/vegetable crops, plus 102 insect pests.",
        f"**{iq_mb:.2f} MB INT8 MobileNetV2** (ONNX), {fp_mb / iq_mb:.1f}× smaller than the {fp_mb:.2f} MB FP32 model, with a {100 * (s['test_overall']['top1'] - q['test_overall']['top1']):.1f} pp drop in overall accuracy.",
        f"**{ARM_LATENCY} per image** vision latency on the Arm Android phone (INT8, measured in the running app).",
        f"**INT8 test accuracy** (per-crop test slices, Table 7): {p1(q['test_Rice']['top1'])} rice, {p1(q['test_Sugarcane']['top1'])} sugarcane, {p1(q['test_Corn']['top1'])} corn, {p1(q['test_Wheat']['top1'])} wheat; {p1(q['test_overall']['top1'])} overall across all {m['n_classes']} classes.",
        "**Safety first**: an uncertainty gate sends low-confidence or severe cases to the nearest Krishi Vigyan Kendra (KVK). Pesticide advice is limited to CIBRC-approved products at label dose.",
    ]))

    A(("h1", "2. Problem and Solution Overview"))
    A(("p", "Smallholder farmers often lose yield when diseases and pests are identified late, and "
            "connectivity in the field is unreliable. Problem Statement 1 asks for an on-device assistant "
            "on Arm hardware that detects crop diseases and pests from images, classifies severity, and "
            "gives actionable, region-specific advice in local languages without depending on the internet."))
    A(("p", "Our solution is a single on-device pipeline. A photo is classified by a Hailo-friendly "
            "MobileNetV2 model (167 classes), severity is estimated from the lesion-to-leaf area ratio, "
            "and a curated knowledge-base card is shown in the selected language. Priority crops are "
            "wheat, rice and sugarcane, then corn, then horticulture crops and insect pests. If the model "
            "is uncertain or the case looks severe, the app escalates to a human extension officer rather "
            "than guessing a spray."))
    A(("table", ["PS1 requirement", "How this system addresses it"], [
        ["Detect diseases and pests", "167-class MobileNetV2 INT8 ONNX covers wheat, rice, sugarcane, corn, 13 fruit/vegetable crops and 102 IP102 insect pests."],
        ["Classify severity levels", "OpenCV lesion-area ratio mapped to Healthy, Mild, Moderate and Severe, with a contour overlay."],
        ["Treatment and intervention advice", "Each matched card gives symptoms, immediate action and prevention. Chemical control is limited to CIBRC-approved products at label dose."],
        ["Region-specific advisory", "Cards include India-region guidance, with stronger coverage for wheat–rice–sugarcane belts."],
        ["Multiple local languages", "The same card is available offline in English, Hindi, Telugu and Punjabi."],
        ["Operate fully offline", "Models, knowledge base and the local Flask app are stored on the phone. The demo runs in airplane mode."],
    ], "Table 1. Official PS1 capabilities and the Phase 1 implementation.", [2.2, 4.5]))

    A(("h1", "3. System Architecture"))
    A(("fig", FIG / "architecture.png", 6.5, "Figure 1. On-device pipeline."))
    A(("table", ["Stage", "Implementation"], [
        ["Vision", "MobileNetV2 (ImageNet initialisation), static input 1×3×224×224, exported to ONNX and statically quantised to INT8 (QDQ) with ONNX Runtime; 167-class softmax."],
        ["Severity", "OpenCV HSV + Lab segmentation of leaf versus lesion pixels; lesion-area ratio mapped to Healthy (<5%), Mild (<20%), Moderate (<45%) and Severe (≥45%); contour overlay shown to the user."],
        ["Uncertainty / KVK gate", "Escalates when confidence < 0.45, entropy > 3.2, top-2 margin < 0.08, or severity is Severe. The app then shows a banner to consult the nearest KVK before spraying."],
        ["Advisory knowledge base", "Offline curated knowledge base of 74 cards in English, Hindi, Telugu and Punjabi: name, symptoms, immediate action, prevention and India-region notes."],
        ["Llama / ExecuTorch path", "Llama 3.2 1B Instruct is the planned on-device reasoning model, exported as an ExecuTorch .pte and used only to rephrase the matched card. Phase 1 status is stated in Section 9."],
    ], "Table 2. Components of the Field Assistant.", [1.7, 5.0]))

    A(("h1", "4. Datasets"))
    A(("p", "The official optional sources PlantVillage and IP102, together with the PlantDoc field set, "
            "do not cover wheat, rice or sugarcane well enough on their own — PlantVillage has none of those "
            "three crops. We therefore merged open Indian and field datasets into a single 167-class index. "
            "Priority crops were up-weighted during training (wheat / rice / sugarcane ×3.2, corn ×2.0, cereal pests ×1.6)."))
    A(("table", ["Crop group", "Images", "Main sources"], [
        ["Wheat", f"{g['Wheat']:,}", "AgriDrone wheat; AgML / GDFC-YOLO wheat disease set"],
        ["Rice", f"{g['Rice']:,}", "Sethy et al. (India); rice bacterial/fungal set"],
        ["Sugarcane", f"{g['Sugarcane']:,}", "Daphal & Koli (Maharashtra); 5-class public set"],
        ["Corn", f"{g['Corn']:,}", "PlantVillage; PlantDoc"],
        ["Fruits / vegetables", f"{g['Fruits_Vegetables_Others']:,}", "PlantVillage; PlantDoc"],
        ["Insect pests", f"{g['Pests']:,}", "IP102 (102 classes)"],
        ["**Total**", f"**{tot['all']:,}**", ""],
    ], "Table 3. Unified dataset by crop group.", [1.7, 1.1, 3.9]))
    A(("table", ["Source", "Images", "Role in this project"], [
        ["PlantVillage (unaugmented)", f"{src['PlantVillage']:,}", "Lab leaf diseases, 38 classes; background class dropped."],
        ["PlantDoc", f"{src['PlantDoc']:,}", "Official field-image set; the official test split is held out as a generalisation check."],
        ["Sethy et al. rice (India)", f"{src['Rice_Sethy_India']:,}", "Rice blight, blast, brown spot and tungro — a priority crop."],
        ["Rice bacterial / fungal set", f"{src['Rice_BacterialFungal_Raw']:,}", "Rice healthy, scald, sheath blight, hispa and related classes."],
        ["Daphal & Koli sugarcane (Maharashtra)", f"{src['Sugarcane_Mendeley_Maharashtra']:,}", "India-collected sugarcane disease images."],
        ["Yaswanth 5-class sugarcane set", f"{src['Sugarcane_Yaswanth']:,}", "Red rot, mosaic, rust, yellow leaf, white leaf and healthy."],
        ["AgriDrone wheat", f"{src['Wheat_AgriDrone']:,}", "Classified wheat disease folders, including rusts and related symptoms."],
        ["AgML / GDFC-YOLO wheat", f"{src['Wheat_AgML_Detection']:,}", "Wheat disease images (Ma 2024; Qian et al. 2025); category IDs checked against the paper."],
        ["IP102 v1.1 (official split)", f"{src['IP102']:,}", "102 insect pest species; cereal pests were up-weighted."],
    ], "Table 4. Image sources actually used, with counts from the unified index.", [2.6, 1.0, 3.1]))
    A(("p", f"Splits: {tot['train']:,} train / {tot['val']:,} validation / {tot['test']:,} test. Official splits are "
            f"kept where they exist: the IP102 official validation split ({sc['val']['ip102_official_val']:,} images) is "
            f"added to validation, the IP102 official test split ({sc['test_pest']['ip102_official_test']:,} images) and "
            f"the PlantDoc official test split ({tot['test_field_plantdoc']} real-field images) are held out. All other "
            "images are split per class with a 10% validation and 12% test fraction. No image path appears in both "
            "train and any evaluation split. Millet data could not be obtained, so millet accuracy is not reported."))
    A(("p", f"Evaluation sets used in Section 12: the overall test set ({tot['test']:,} images, which includes "
            f"{sc['test']['by_group']['Pests']:,} IP102 images but not the IP102 official test); the pest test set "
            f"({tot['test_pest']:,} images = {sc['test_pest']['ip102_official_test']:,} IP102 official test + "
            f"{sc['test_pest']['from_stratified_test']:,} pest images from the overall test set); and per-crop test slices, "
            "which take a crop's images from the overall test set plus any PlantDoc official-test images of that crop "
            f"(Corn: {sc['test_Corn']['n']} = {sc['test']['by_group']['Corn']} + {sc['test_Corn']['by_source']['PlantDoc (official test)']} PlantDoc field images; "
            f"Fruits / vegetables: {sc['test_Fruits_Vegetables_Others']['n']:,} = {sc['test']['by_group']['Fruits_Vegetables_Others']:,} + "
            f"{sc['test_Fruits_Vegetables_Others']['by_source']['PlantDoc (official test)']})."))

    A(("h1", "5. Vision Model Architecture and Training"))
    A(("p", "The vision model is MobileNetV2, chosen because it is compact, Hailo-friendly and practical on a "
            "phone CPU. The network is initialised from ImageNet weights, takes a static 1×3×224×224 input, "
            "and is trained with a two-stage recipe: the backbone is first frozen, then the last six inverted-"
            "residual blocks are fine-tuned. A WeightedRandomSampler emphasises wheat, rice, sugarcane, corn and "
            "cereal pests, as described above."))
    A(("p", f"Training ran on a CPU under a fixed 22-minute training budget, which stopped it after "
            f"{len(h['val_acc'])} epochs: two with the backbone frozen and one fine-tuning epoch (the plan allowed "
            "up to four). Each epoch draws 18,000 weighted samples, so the model saw about "
            f"{18000 * len(h['val_acc']):,} sampled images, fewer than one pass over the {tot['train']:,}-image training set. "
            "The model is therefore under-trained, and longer training is the first item for the next phase."))
    A(("p", f"**Why validation accuracy (best {100 * m['best_val_acc']:.2f}%) is below test accuracy ({p1(s['test_overall']['top1'])} FP32).** "
            "The two numbers are measured on sets with very different mixes of easy and hard classes, not on "
            "comparable data:"))
    A(("bullets", [
        f"The per-epoch validation value in Figure 2 uses a {sc['in_training_val_subset']['n']:,}-image class-balanced "
        f"subset of the validation split (to keep epochs fast). Because 102 of the 167 classes are insect pests, "
        f"{sc['in_training_val_subset']['by_group']['Pests']:,} of those {sc['in_training_val_subset']['n']:,} images are pests, the hardest group.",
        f"On the full validation split ({s['val']['n']:,} images), evaluated after training, top-1 is {p1(s['val']['top1'])}. "
        f"This split is still {100 * s['val']['by_group']['Pests']['n'] / s['val']['n']:.0f}% pests "
        f"({s['val']['by_group']['Pests']['n']:,} images), because the IP102 official validation split was added to it.",
        f"The overall test set is only {100 * s['test_overall']['by_group']['Pests']['n'] / s['test_overall']['n']:.0f}% pests "
        f"({s['test_overall']['by_group']['Pests']['n']:,} of {s['test_overall']['n']:,}), and most of the rest are PlantVillage lab leaves, which are easy.",
        "Per group, validation and test agree closely (FP32 top-1, full validation vs test): "
        + "; ".join(f"{lbl} {p1(s['val']['by_group'][k]['top1'])} vs {p1(s['test_overall']['by_group'][k]['top1'])}"
                    for lbl, k in [("pests", "Pests"), ("wheat", "Wheat"), ("rice", "Rice"), ("sugarcane", "Sugarcane"),
                                   ("corn", "Corn"), ("fruits / vegetables", "Fruits_Vegetables_Others")])
        + ". Each group agrees within about 2.5 points, so the gap comes from the class mix, not from leakage (no image is shared between train and any evaluation split).",
    ]))
    A(("p", "Exports included in the repository are `models/crop_pest_vision.pt`, `crop_pest_vision_fp32.onnx` "
            "(ONNX opset 13, input name `input`, output name `logits`), its shape-inferred copy "
            "`crop_pest_vision_fp32_prep.onnx` (the input to INT8 quantisation) and the deployed "
            "`crop_pest_vision_int8.onnx`. A 100-image calibration folder, `models/hailo_calib/`, is included "
            "for a later Hailo HEF compile; `bash vision/compile_hailo_hef.sh --check` validates these inputs "
            "without the Hailo compiler. Training and validation curves are shown in Figure 2."))
    A(("fig", RESULTS / "training_curves.png", 6.0, "Figure 2. Training and validation loss and accuracy per epoch (two-stage fine-tuning). The validation curve uses the 2,000-image class-balanced subset described above."))

    A(("h1", "6. INT8 Quantisation"))
    A(("p", "The deployed phone model is produced by static post-training quantisation (PTQ) to INT8 in the "
            "QDQ format, using ONNX Runtime. This is the model packaged in `models/android/` and loaded by "
            "the Termux app. We compare the FP32 and INT8 networks on the same held-out splits (Section 12)."))
    A(("table", ["Model", "Size", "Role"], [
        ["MobileNetV2 FP32 ONNX", f"{fp_mb:.2f} MB", "Reference network, also the starting point for a later Hailo compile."],
        ["MobileNetV2 INT8 ONNX (QDQ)", f"{iq_mb:.2f} MB", "Deployed Phase 1 model on the Arm Android phone."],
    ], f"Table 5. Quantisation reduces model size by {fp_mb / iq_mb:.1f}×. Overall INT8 accuracy is {p1(q['test_overall']['top1'])}, a {100 * (s['test_overall']['top1'] - q['test_overall']['top1']):.1f} pp change from FP32.", [2.6, 1.2, 2.9]))

    A(("h1", "7. Severity Estimation"))
    A(("p", "Public disease datasets used here label identity, not severity. Following the intended PS1 "
            "capability, we estimate severity on the device from the image itself. OpenCV is used to "
            "segment the leaf (HSV and Lab colour cues) and the lesion pixels on that leaf. The lesion-area "
            "ratio is then mapped to four tiers:"))
    A(("table", ["Tier", "Lesion-area ratio", "How it is used"], [
        ["Healthy", "< 5%", "Shown as a healthy or very lightly affected leaf."],
        ["Mild", "5% to < 20%", "Advisory stresses monitoring and prevention."],
        ["Moderate", "20% to < 45%", "Advisory stresses timely intervention at label dose."],
        ["Severe", "≥ 45%", "Automatically escalated to the KVK banner, in addition to the advisory card."],
    ], "Table 6. Severity tiers computed from diseased pixels divided by leaf area.", [1.4, 1.6, 3.7]))
    A(("p", "The app draws a contour overlay (leaf in green, lesions in red) and prints the tier and "
            "lesion-area percentage on the image so the farmer can see what the estimate is based on."))
    A(("fig", FIG / "severity_examples.jpg", 6.0, "Figure 3. Severity overlays: green outlines the leaf, red marks lesion pixels; the tier and lesion-area percentage are printed on the image."))

    A(("h1", "8. Four-Language Offline Knowledge Base and Advisory"))
    A(("p", "Advice is not generated freely by a language model. It is looked up from a curated offline "
            "knowledge base of 74 cards (`advisory/kb.json`). Each card is stored in English, Hindi, Telugu "
            "and Punjabi and contains the disease or pest name, a short description of what the farmer is "
            "seeing, immediate action, prevention, and India-region notes. Wheat, rice and sugarcane cards "
            "emphasise the relevant growing belts."))
    A(("p", "Chemical recommendations, where present, are limited to CIBRC-approved products and always "
            "direct the user to the label dose. The knowledge base includes a standing disclaimer that the "
            "assistant is decision support, not a government prescription. If no exact card is found, a "
            "conservative fallback is shown rather than invented text. This is how treatment, prevention "
            "and region-specific guidance are delivered in Phase 1, fully offline."))

    A(("h1", "9. Llama 3.2 1B Instruct and ExecuTorch — Status"))
    A(("p", "PS1 requires a model from the Llama family for the advisory or reasoning component, deployed "
            "on-device with ExecuTorch as the reference runtime. We have prepared that path and state its "
            "present status honestly."))
    A(("bullets", [
        "**Intended model and runtime**: Meta Llama 3.2 1B Instruct, exported to an INT8 / XNNPACK ExecuTorch `.pte` (script: `advisory/setup_executorch_llama.sh`).",
        "**How it will be used**: `advisory/runner.py` may only *rephrase* the already-matched knowledge-base card in the selected language. The prompt forbids adding any pesticide, dose or product that is not already in the card.",
        "**What is in this Phase 1 submission**: the export script, the grounded runner, and the four-language knowledge base. The gated Llama weights and the `.pte` are not included in the repository (they are large and licence-restricted and must not be redistributed).",
        "**What the Phase 1 phone demo uses**: the curated knowledge base, which already returns complete offline advice in all four languages when the `.pte` is absent.",
        "**Expected resource need (published Arm ExecuTorch reference for this 1B INT8 build, not a measurement of ours)**: about 1.76 GB model size and about 2.07 GB peak RAM on a Raspberry Pi 5 with 16 GB memory. A typical 4 GB phone should keep using the knowledge-base path.",
        "**Next phase**: export the `.pte`, load it on the Arm target, and measure Llama latency, RAM and power. Vision and Llama will be run sequentially so they do not compete for memory.",
    ]))
    A(("p", "If a Hailo accelerator is introduced later, the two pipelines will remain separate, as required: "
            "the vision model would run through HailoRT on the Hailo NPU, and Llama would run through "
            "ExecuTorch on the Arm CPU. The Phase 1 demo does not use Hailo; a 100-image calibration set "
            "and a compile script are included so that path can be taken up in the next phase."))

    A(("h1", "10. Uncertainty Handling and KVK Escalation"))
    A(("p", "The assistant is designed to withhold a confident spray recommendation when it should not "
            "be trusted. A case is escalated when any of the following holds: softmax confidence below 0.45, "
            "prediction entropy above 3.2, a top-2 margin below 0.08, or a Severe lesion-area tier. "
            "Mycotoxin-relevant diagnoses such as Fusarium head blight are also treated as cases for "
            "human review."))
    A(("p", "On escalation the app shows a clear banner asking the farmer to take the photo to the nearest "
            "Krishi Vigyan Kendra, State Agricultural University or cane officer before spraying, and not "
            "to guess a chemical. This is part of the on-device application, not a cloud service."))

    A(("h1", "11. Arm Device Deployment"))
    A(("p", "The official Phase 1 hardware is an Arm-based Android smartphone, which is an accepted platform "
            "for this problem statement. The inference server (Python, ONNX Runtime) runs in Termux and "
            "serves a lightweight local web app at 127.0.0.1, opened in the phone browser. The user interface "
            "has no CDN and makes no network calls, so the system works in airplane mode."))
    A(("bullets", [
        "**Input**: take a photo with the camera, or choose one from the gallery.",
        "**Output**: original image and severity overlay, predicted class, confidence, lesion-area percentage, severity tier, inference time, and the advisory card in the selected language.",
        "**Escalation**: a red KVK banner for uncertain or severe cases.",
        "**Languages**: English, Hindi, Telugu and Punjabi, switchable on the same result.",
        "**Packaging**: the INT8 ONNX model, labels, knowledge base and application code are stored on the device (`models/android/`, `advisory/`, `app/`).",
    ]))
    A(("p", "A laptop copy of the same Flask app is available for development (`run_local.sh` / `run_local.bat`). "
            "Performance numbers reported as Arm results below were measured on the phone, not on a development PC. "
            "A Raspberry Pi 5, with or without a Hailo AI HAT+, is a planned Phase 2 option and is not required for this Phase 1 demo."))

    A(("h1", "12. Results"))
    A(("p", "Accuracy is reported on held-out test data. INT8 is the model deployed on the phone. We report "
            "top-1 accuracy and macro-F1 (which summarises per-class precision and recall). A crop-group "
            "confusion matrix is included so that error patterns can be inspected. Separate per-class "
            "precision and recall tables, and on-device RAM and power, will be measured and reported in "
            "the next phase rather than estimated here."))
    def row(lbl, key):
        f, i = s[key], q[key]
        return [lbl, f"{i['n']:,}", p1(f["top1"]), f"**{p1(i['top1'])}**", f"{100 * (i['top1'] - f['top1']):+.1f}", p1(i["macro_f1"])]
    A(("table", ["Test split", "Images", "FP32 top-1", "INT8 top-1", "Δ (pp)", "INT8 macro-F1"], [
        row("Wheat", "test_Wheat"), row("Rice", "test_Rice"), row("Sugarcane", "test_Sugarcane"),
        row("Corn", "test_Corn"), row("Fruits / vegetables", "test_Fruits_Vegetables_Others"),
        row("Insect pests (IP102)", "test_pest"), row("Field images (PlantDoc)", "test_field_plantdoc"),
        row("Overall (167 classes)", "test_overall"),
    ], f"Table 7. FP32 vs INT8 accuracy on the evaluation sets defined in Section 4. The Corn and Fruits / vegetables slices include PlantDoc field images; the pest set includes the IP102 official test. Overall top-3 accuracy (FP32): {p1(s['test_overall']['top3'])}.", [2.0, 0.85, 0.95, 0.95, 0.75, 1.2]))
    def grow(lbl, k):
        f, i = s["test_overall"]["by_group"][k], q["test_overall"]["by_group"][k]
        return [lbl, f"{i['n']:,}", p1(f["top1"]), f"**{p1(i['top1'])}**", f"{100 * (i['top1'] - f['top1']):+.1f}", p1(i["macro_f1"])]
    A(("p", "For reference, Table 8 breaks the overall test set down by crop group. It has no PlantDoc field "
            "images and no IP102 official-test images, so the Corn, Fruits / vegetables and Pests counts differ from Table 7."))
    A(("table", ["Group (overall test)", "Images", "FP32 top-1", "INT8 top-1", "Δ (pp)", "INT8 macro-F1"], [
        grow("Wheat", "Wheat"), grow("Rice", "Rice"), grow("Sugarcane", "Sugarcane"), grow("Corn", "Corn"),
        grow("Fruits / vegetables", "Fruits_Vegetables_Others"), grow("Insect pests", "Pests"),
    ], "Table 8. Overall test set by crop group, FP32 vs INT8.", [2.0, 0.85, 0.95, 0.95, 0.75, 1.2]))
    A(("fig", FIG / "accuracy_fp32_vs_int8.png", 6.5, "Figure 4. Top-1 accuracy by test split, FP32 versus deployed INT8."))
    A(("p", "Quantisation cuts model size by 3.5× while overall accuracy drops by only about one point. "
            "The confusion matrix shows that crop groups are rarely confused with each other; most errors "
            "are between diseases of the same crop and between visually similar pests."))
    A(("fig", RESULTS / "confusion_matrix_groups.png", 4.6, "Figure 5. Confusion matrix collapsed to crop groups (FP32, overall test). The millet row is empty because millet data is planned for the next phase."))
    A(("table", ["Metric", "Phase 1 result"], [
        ["Vision model", "MobileNetV2, INT8 ONNX, 167 classes"],
        ["Model size", f"{iq_mb:.2f} MB INT8 (FP32: {fp_mb:.2f} MB)"],
        ["Vision inference latency (Arm Android phone)", f"{ARM_LATENCY} per image, measured in the running app"],
        ["On-device RAM (Arm phone)", "To be measured in the next phase (scripts/measure_phone.py)"],
        ["On-device power (Arm phone)", "To be measured in the next phase (scripts/measure_phone.py)"],
        ["Llama 3.2 1B latency / RAM / power", "To be measured in the next phase, after the ExecuTorch .pte is loaded on the Arm target"],
        ["Network required", "None (airplane mode)"],
        ["Languages", "English, Hindi, Telugu, Punjabi"],
    ], "Table 9. Deployment and performance summary. Unmeasured Arm metrics are left to the next phase.", [3.2, 3.5]))
    A(("p", "Usability of the complete application was checked in the offline phone demo: a user can capture "
            "or select a photo, read the class, confidence and severity overlay, switch among the four "
            "languages, and see the KVK banner when the gate is triggered — all without a network connection."))

    A(("h1", "13. Limitations and Future Work"))
    A(("p", "We are explicit about what Phase 1 does not yet do well, and what will be taken up next."))
    A(("bullets", [
        f"**Field photographs**. Accuracy on the held-out PlantDoc field set is {p1(q['test_field_plantdoc']['top1'])} INT8, well below lab-image accuracy. More labelled Indian field photos, followed by fine-tuning, are the main need.",
        f"**Pest recognition**. Top-1 accuracy across 102 IP102 classes is {p1(q['test_pest']['top1'])}. Confusions remain among visually similar insects.",
        "**Millets** are not yet covered, because a usable millet dataset could not be obtained.",
        "**Llama 3.2 1B** is prepared as an ExecuTorch path but is not yet loaded on the phone; Phase 1 advice is the grounded knowledge base.",
        "**Short training**. The vision model was trained for only 3 epochs under a 22-minute CPU budget (Section 5). Longer training on a GPU, with validation on the full split each epoch, is expected to raise accuracy, especially for pests and wheat.",
        "**RAM and power** on the Arm phone, and a full end-to-end pipeline time that includes optional Llama generation, will be measured in the next phase. `scripts/measure_phone.py` is included for this: in Termux it records inference latency, process RAM (VmRSS / VmHWM from /proc/self/status) and battery current from `termux-battery-status`, and writes `results/phone_measure.json`.",
        "**Raspberry Pi 5 + Hailo AI HAT+** remains a field-kiosk option: the HEF calibration set is ready, and the two pipelines will be documented separately if that hardware is used.",
        "**Wheat macro-F1** is low relative to top-1 accuracy, which points to uneven per-class performance inside the wheat group and is a target for more balanced data and training.",
    ]))

    A(("h1", "14. References"))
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
    doc.core_properties.subject = ""
    doc.save(dest)
    _strip_docx_dates(dest)


def _strip_docx_dates(path):
    """Remove created/modified timestamps from the docx core properties."""
    import zipfile
    from io import BytesIO
    buf = BytesIO()
    with zipfile.ZipFile(path, "r") as zin, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "docProps/core.xml":
                data = re.sub(br"<dcterms:created[^>]*>.*?</dcterms:created>", b"", data)
                data = re.sub(br"<dcterms:modified[^>]*>.*?</dcterms:modified>", b"", data)
            zout.writestr(item, data)
    path.write_bytes(buf.getvalue())


def clean_pdf_metadata(path):
    """Keep only title/author; drop producer, creator and dates."""
    code = (
        "import sys\nfrom pypdf import PdfReader, PdfWriter\n"
        "r = PdfReader(sys.argv[1]); w = PdfWriter()\n"
        "[w.add_page(p) for p in r.pages]\n"
        "w.add_metadata({'/Title': 'Bharat AI-SoC PS1 Phase 1 Report', "
        "'/Author': 'Atluri Sriya, Gauri Gupta', '/Producer': '', '/Creator': '', "
        "'/CreationDate': '', '/ModDate': ''})\n"
        "w.write(sys.argv[1])\n"
    )
    venv = Path("/workspace/report_tools_venv/bin/python")
    for py in (str(venv) if venv.exists() else None, "python3"):
        if not py:
            continue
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
