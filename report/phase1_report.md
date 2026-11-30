# Offline Field Assistant: Crop Disease and Pest Detection on Arm

**Bharat AI-SoC Challenge 2026–27 · Problem Statement 1 · Phase 1 Report**

**Team:** Atluri Sriya, Gauri Gupta  
**Institute:** National Institute of Technology Delhi  
**Faculty mentor:** Dr. Dhandapani Vaithiyanathan  
**Code:** GitHub: <repo link>

## 1. Summary

We built an offline assistant that lets a farmer photograph a leaf or pest, get the disease or pest name with a severity estimate, and read treatment and prevention advice in English, Hindi, Telugu or Punjabi. Everything runs on an Arm Android phone in airplane mode.

- **167 classes**: diseases of wheat, rice, sugarcane, corn and 13 fruit/vegetable crops, plus 102 insect pests.
- **2.8 MB INT8 model** (MobileNetV2), 3.5× smaller than FP32 with a 1.2 pp accuracy drop.
- **~28–30 ms per image** on the Arm Android phone (INT8, on-device).
- **INT8 test accuracy**: 82.8% rice, 85.9% sugarcane, 88.7% corn, 73.0% wheat; 68.6% overall across all 167 classes.
- **Safety first**: an uncertainty gate sends low-confidence or severe cases to the nearest Krishi Vigyan Kendra (KVK); pesticide advice is limited to CIBRC-approved products at label dose.

## 2. Problem Statement

Smallholder farmers often lose yield because diseases and pests are identified late, and connectivity in the field is unreliable. PS1 asks for an edge-AI field assistant on Arm that detects crop diseases and pests from images, estimates severity, and gives actionable local-language advice without depending on the cloud. Our focus crops are those that matter most in India and are missing from common public benchmarks: wheat, rice and sugarcane, with corn and horticulture crops as secondary coverage.

## 3. System Architecture

![Figure 1. On-device pipeline.](../report/figures/architecture.png)

*Figure 1. On-device pipeline.*

| Stage | Implementation |
| --- | --- |
| Vision | MobileNetV2 (ImageNet init), static input 1×3×224×224, exported to ONNX and statically quantised to INT8 (QDQ) with ONNX Runtime; 167-class softmax. |
| Severity | OpenCV HSV + Lab segmentation of leaf vs. lesion pixels; lesion-area ratio mapped to Healthy (<5%), Mild (<20%), Moderate (<45%), Severe (≥45%); contour overlay shown to the user. |
| Uncertainty / KVK gate | Escalates when confidence < 0.45, entropy > 3.2, top-2 margin < 0.08, or severity is Severe. The app then shows a banner to consult the nearest KVK before spraying. |
| Advisory | Offline curated knowledge base of 74 cards in English, Hindi, Telugu and Punjabi: symptoms, immediate action, prevention, India-region focus and severity notes. Chemical control limited to CIBRC-approved products at label dose. |
| LLM (Phase 2) | Llama 3.2 1B Instruct on-device via ExecuTorch, used only to rephrase and answer follow-ups grounded in the matched card. It cannot introduce new products or doses. |

*Table 1. Components of the Field Assistant.*

## 4. Deployment on Arm

The Phase 1 demo runs entirely on an Arm Android phone. The inference server (Python, ONNX Runtime) runs in Termux and serves a lightweight local web app at 127.0.0.1, opened in the phone's browser. No request leaves the device, so it works in airplane mode.

- **Input**: take a photo with the camera or choose one from the gallery.
- **Output**: original image and severity overlay, predicted class, confidence, lesion-area %, severity tier, inference time, and the advisory card in the selected language.
- **Escalation**: red KVK banner for uncertain or severe cases.

| Metric | Value |
| --- | --- |
| Model | MobileNetV2, INT8 ONNX |
| Model size | 2.82 MB (FP32: 9.72 MB) |
| Classes | 167 |
| Vision inference latency (Arm Android phone) | ~28–30 ms per image |
| Network required | None (airplane mode) |
| Languages | English, Hindi, Telugu, Punjabi |

*Table 2. Deployment summary. Latency is measured on the Arm phone in the running app.*

## 5. Datasets

PlantVillage has no wheat, rice or sugarcane, so we merged open datasets that cover these crops, including India-collected rice and sugarcane images, into a single 167-class index. Priority crops were up-weighted during training (wheat/rice/sugarcane ×3.2, corn ×2.0, cereal pests ×1.6).

| Crop group | Images | Main sources |
| --- | --- | --- |
| Wheat | 7,106 | AgriDrone wheat; AgML / GDFC-YOLO wheat disease set |
| Rice | 7,633 | Sethy et al. (India); rice bacterial/fungal set |
| Sugarcane | 2,824 | Daphal & Koli (Maharashtra); 5-class public set |
| Corn | 4,228 | PlantVillage; PlantDoc |
| Fruits / vegetables | 52,655 | PlantVillage; PlantDoc |
| Insect pests | 75,222 | IP102 (102 classes) |
| **Total** | **149,668** |  |

*Table 3. Unified dataset by crop group.*

Splits: 93,061 train / 19,435 validation / 14,317 test (stratified 75/10/15). Official splits are kept where they exist: IP102 test (28,030 images) and the PlantDoc field test (236 real-field images), which is held out as a generalisation check.

## 6. Results

All accuracy figures are on held-out test data. INT8 is the model deployed on the phone.

| Test split | Images | FP32 top-1 | INT8 top-1 | Δ (pp) | INT8 macro-F1 |
| --- | --- | --- | --- | --- | --- |
| Wheat | 853 | 76.1% | **73.0%** | -3.0 | 15.6% |
| Rice | 917 | 87.4% | **82.8%** | -4.6 | 26.1% |
| Sugarcane | 340 | 87.9% | **85.9%** | -2.1 | 48.0% |
| Corn | 530 | 88.7% | **88.7%** | +0.0 | 27.4% |
| Fruits / vegetables | 6,502 | 85.0% | **84.6%** | -0.4 | 31.3% |
| Insect pests (IP102) | 28,030 | 42.1% | **41.1%** | -0.9 | 21.8% |
| Field images (PlantDoc) | 236 | 28.4% | **20.3%** | -8.1 | 8.4% |
| Overall (167 classes) | 14,317 | 69.8% | **68.6%** | -1.2 | 50.5% |

*Table 4. FP32 vs INT8 accuracy. Overall top-3 accuracy (FP32): 82.8%.*

![Figure 2. Top-1 accuracy by test split, FP32 vs deployed INT8.](../report/figures/accuracy_fp32_vs_int8.png)

*Figure 2. Top-1 accuracy by test split, FP32 vs deployed INT8.*

Quantisation cuts model size by 3.5× while overall accuracy drops by only about 1 point. The confusion matrix shows the crop groups are rarely confused with each other; most errors are between diseases of the same crop and between visually similar pests.

![Figure 3. Confusion matrix collapsed to crop groups (FP32, overall test). The millet row is empty because millet data is planned for Phase 2.](../results/confusion_matrix_groups.png)

*Figure 3. Confusion matrix collapsed to crop groups (FP32, overall test). The millet row is empty because millet data is planned for Phase 2.*

![Figure 4. Severity overlays: green outlines the leaf, red marks lesion pixels; the tier and lesion-area % are printed on the image.](../report/figures/severity_examples.jpg)

*Figure 4. Severity overlays: green outlines the leaf, red marks lesion pixels; the tier and lesion-area % are printed on the image.*

![Figure 5. Training and validation loss/accuracy per epoch (two-stage fine-tuning).](../results/training_curves.png)

*Figure 5. Training and validation loss/accuracy per epoch (two-stage fine-tuning).*

## 7. Responsible Use

The assistant is decision support, not a prescription. It never generates pesticide doses; advice points to CIBRC-approved labels. Uncertain, severe or mycotoxin-relevant cases (e.g. Fusarium head blight) are escalated to the nearest KVK, State Agricultural University or cane officer.

## 8. Limitations

- Accuracy on real field photos (PlantDoc, 20.3% INT8) is well below lab-image accuracy; more Indian field data is the main need.
- Pest recognition across 102 IP102 classes is moderate (41.1%).
- Millets are not yet covered.

## 9. Phase 2 Plan

- **On-device LLM**: Llama 3.2 1B Instruct via ExecuTorch for conversational, card-grounded advice in local languages.
- **Raspberry Pi 5 + Hailo AI HAT+**: compile the vision model to a Hailo HEF (calibration set prepared) as a field-kiosk option alongside the phone.
- **More field data**: collect and label photos from Indian farms with KVK partners, and fine-tune for field robustness.
- **Millets**: add pearl millet and finger millet diseases.
- **Performance profiling**: full latency, memory and power profiling on the Arm targets.

## 10. References

- Hughes & Salathé, PlantVillage; Singh et al., PlantDoc (2020); Wu et al., IP102 (CVPR 2019).
- Sethy et al., Rice leaf disease images (India), Mendeley Data.
- Daphal & Koli, Sugarcane leaf disease dataset (Maharashtra), Mendeley Data.
- Ma (2024), Wheat dataset, Zenodo; Qian et al. (2025), GDFC-YOLO, Agriculture 15:1526.
- Sandler et al., MobileNetV2 (CVPR 2018); ONNX Runtime quantisation; Meta Llama 3.2; PyTorch ExecuTorch; Hailo Dataflow Compiler.
