# Offline Field Assistant: Crop Disease and Pest Detection on Arm

**Bharat AI-SoC Challenge 2026–27 · Problem Statement 1 · Phase 1 Report**

**Team:** Atluri Sriya, Gauri Gupta  
**Institute:** National Institute of Technology Delhi  
**Faculty mentor:** Dr. Dhandapani Vaithiyanathan  
**Code:** GitHub: https://github.com/sriyaatluri123-spec/bharat-ai-soc-ps1

## 1. Summary

We built an offline Field Assistant that lets a farmer photograph a leaf or pest, get the disease or pest name with a severity estimate, and read treatment and prevention advice in English, Hindi, Telugu or Punjabi. The Phase 1 system runs entirely on an Arm Android phone, including in airplane mode, with no cloud calls.

- **167 classes**: diseases of wheat, rice, sugarcane, corn and 13 fruit/vegetable crops, plus 102 insect pests.
- **2.82 MB INT8 MobileNetV2** (ONNX), 3.5× smaller than the 9.72 MB FP32 model, with a 1.2 pp drop in overall accuracy.
- **~28–30 ms per image** vision latency on the Arm Android phone (INT8, measured in the running app).
- **INT8 test accuracy** (per-crop test slices, Table 7): 82.8% rice, 85.9% sugarcane, 88.7% corn, 73.0% wheat; 68.6% overall across all 167 classes.
- **Safety first**: an uncertainty gate sends low-confidence or severe cases to the nearest Krishi Vigyan Kendra (KVK). Pesticide advice is limited to CIBRC-approved products at label dose.

## 2. Problem and Solution Overview

Smallholder farmers often lose yield when diseases and pests are identified late, and connectivity in the field is unreliable. Problem Statement 1 asks for an on-device assistant on Arm hardware that detects crop diseases and pests from images, classifies severity, and gives actionable, region-specific advice in local languages without depending on the internet.

Our solution is a single on-device pipeline. A photo is classified by a Hailo-friendly MobileNetV2 model (167 classes), severity is estimated from the lesion-to-leaf area ratio, and a curated knowledge-base card is shown in the selected language. Priority crops are wheat, rice and sugarcane, then corn, then horticulture crops and insect pests. If the model is uncertain or the case looks severe, the app escalates to a human extension officer rather than guessing a spray.

| PS1 requirement | How this system addresses it |
| --- | --- |
| Detect diseases and pests | 167-class MobileNetV2 INT8 ONNX covers wheat, rice, sugarcane, corn, 13 fruit/vegetable crops and 102 IP102 insect pests. |
| Classify severity levels | OpenCV lesion-area ratio mapped to Healthy, Mild, Moderate and Severe, with a contour overlay. |
| Treatment and intervention advice | Each matched card gives symptoms, immediate action and prevention. Chemical control is limited to CIBRC-approved products at label dose. |
| Region-specific advisory | Cards include India-region guidance, with stronger coverage for wheat–rice–sugarcane belts. |
| Multiple local languages | The same card is available offline in English, Hindi, Telugu and Punjabi. |
| Operate fully offline | Models, knowledge base and the local Flask app are stored on the phone. The demo runs in airplane mode. |

*Table 1. Official PS1 capabilities and the Phase 1 implementation.*

## 3. System Architecture

![Figure 1. On-device pipeline.](../report/figures/architecture.png)

*Figure 1. On-device pipeline.*

| Stage | Implementation |
| --- | --- |
| Vision | MobileNetV2 (ImageNet initialisation), static input 1×3×224×224, exported to ONNX and statically quantised to INT8 (QDQ) with ONNX Runtime; 167-class softmax. |
| Severity | OpenCV HSV + Lab segmentation of leaf versus lesion pixels; lesion-area ratio mapped to Healthy (<5%), Mild (<20%), Moderate (<45%) and Severe (≥45%); contour overlay shown to the user. |
| Uncertainty / KVK gate | Escalates when confidence < 0.45, entropy > 3.2, top-2 margin < 0.08, or severity is Severe. The app then shows a banner to consult the nearest KVK before spraying. |
| Advisory knowledge base | Offline curated knowledge base of 74 cards in English, Hindi, Telugu and Punjabi: name, symptoms, immediate action, prevention and India-region notes. |
| Llama / ExecuTorch path | Llama 3.2 1B Instruct is the planned on-device reasoning model, exported as an ExecuTorch .pte and used only to rephrase the matched card. Phase 1 status is stated in Section 9. |

*Table 2. Components of the Field Assistant.*

## 4. Datasets

The official optional sources PlantVillage and IP102, together with the PlantDoc field set, do not cover wheat, rice or sugarcane well enough on their own — PlantVillage has none of those three crops. We therefore merged open Indian and field datasets into a single 167-class index. Priority crops were up-weighted during training (wheat / rice / sugarcane ×3.2, corn ×2.0, cereal pests ×1.6).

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

| Source | Images | Role in this project |
| --- | --- | --- |
| PlantVillage (unaugmented) | 54,305 | Lab leaf diseases, 38 classes; background class dropped. |
| PlantDoc | 2,578 | Official field-image set; the official test split is held out as a generalisation check. |
| Sethy et al. rice (India) | 5,932 | Rice blight, blast, brown spot and tungro — a priority crop. |
| Rice bacterial / fungal set | 1,701 | Rice healthy, scald, sheath blight, hispa and related classes. |
| Daphal & Koli sugarcane (Maharashtra) | 303 | India-collected sugarcane disease images. |
| Yaswanth 5-class sugarcane set | 2,521 | Red rot, mosaic, rust, yellow leaf, white leaf and healthy. |
| AgriDrone wheat | 3,381 | Classified wheat disease folders, including rusts and related symptoms. |
| AgML / GDFC-YOLO wheat | 3,725 | Wheat disease images (Ma 2024; Qian et al. 2025); category IDs checked against the paper. |
| IP102 v1.1 (official split) | 75,222 | 102 insect pest species; cereal pests were up-weighted. |

*Table 4. Image sources actually used, with counts from the unified index.*

Splits: 93,061 train / 19,435 validation / 14,317 test. Official splits are kept where they exist: the IP102 official validation split (7,508 images) is added to validation, the IP102 official test split (22,619 images) and the PlantDoc official test split (236 real-field images) are held out. All other images are split per class with a 10% validation and 12% test fraction. No image path appears in both train and any evaluation split. Millet data could not be obtained, so millet accuracy is not reported.

Evaluation sets used in Section 12: the overall test set (14,317 images, which includes 5,411 IP102 images but not the IP102 official test); the pest test set (28,030 images = 22,619 IP102 official test + 5,411 pest images from the overall test set); and per-crop test slices, which take a crop's images from the overall test set plus any PlantDoc official-test images of that crop (Corn: 530 = 504 + 26 PlantDoc field images; Fruits / vegetables: 6,502 = 6,292 + 210).

## 5. Vision Model Architecture and Training

The vision model is MobileNetV2, chosen because it is compact, Hailo-friendly and practical on a phone CPU. The network is initialised from ImageNet weights, takes a static 1×3×224×224 input, and is trained with a two-stage recipe: the backbone is first frozen, then the last six inverted-residual blocks are fine-tuned. A WeightedRandomSampler emphasises wheat, rice, sugarcane, corn and cereal pests, as described above.

Training ran on a CPU under a fixed 22-minute training budget, which stopped it after 3 epochs: two with the backbone frozen and one fine-tuning epoch (the plan allowed up to four). Each epoch draws 18,000 weighted samples, so the model saw about 54,000 sampled images, fewer than one pass over the 93,061-image training set. The model is therefore under-trained, and longer training is the first item for the next phase.

**Why validation accuracy (best 54.25%) is below test accuracy (69.8% FP32).** The two numbers are measured on sets with very different mixes of easy and hard classes, not on comparable data:

- The per-epoch validation value in Figure 2 uses a 2,000-image class-balanced subset of the validation split (to keep epochs fast). Because 102 of the 167 classes are insect pests, 1,211 of those 2,000 images are pests, the hardest group.
- On the full validation split (19,435 images), evaluated after training, top-1 is 59.1%. This split is still 62% pests (12,013 images), because the IP102 official validation split was added to it.
- The overall test set is only 38% pests (5,411 of 14,317), and most of the rest are PlantVillage lab leaves, which are easy.
- Per group, validation and test agree closely (FP32 top-1, full validation vs test): pests 42.6% vs 42.7%; wheat 77.6% vs 76.1%; rice 84.9% vs 87.4%; sugarcane 89.7% vs 87.9%; corn 89.3% vs 90.9%; fruits / vegetables 86.5% vs 87.0%. Each group agrees within about 2.5 points, so the gap comes from the class mix, not from leakage (no image is shared between train and any evaluation split).

Exports included in the repository are `models/crop_pest_vision.pt`, `crop_pest_vision_fp32.onnx` (ONNX opset 13, input name `input`, output name `logits`), its shape-inferred copy `crop_pest_vision_fp32_prep.onnx` (the input to INT8 quantisation) and the deployed `crop_pest_vision_int8.onnx`. A 100-image calibration folder, `models/hailo_calib/`, is included for a later Hailo HEF compile; `bash vision/compile_hailo_hef.sh --check` validates these inputs without the Hailo compiler. Training and validation curves are shown in Figure 2.

![Figure 2. Training and validation loss and accuracy per epoch (two-stage fine-tuning). The validation curve uses the 2,000-image class-balanced subset described above.](../results/training_curves.png)

*Figure 2. Training and validation loss and accuracy per epoch (two-stage fine-tuning). The validation curve uses the 2,000-image class-balanced subset described above.*

## 6. INT8 Quantisation

The deployed phone model is produced by static post-training quantisation (PTQ) to INT8 in the QDQ format, using ONNX Runtime. This is the model packaged in `models/android/` and loaded by the Termux app. We compare the FP32 and INT8 networks on the same held-out splits (Section 12).

| Model | Size | Role |
| --- | --- | --- |
| MobileNetV2 FP32 ONNX | 9.72 MB | Reference network, also the starting point for a later Hailo compile. |
| MobileNetV2 INT8 ONNX (QDQ) | 2.82 MB | Deployed Phase 1 model on the Arm Android phone. |

*Table 5. Quantisation reduces model size by 3.5×. Overall INT8 accuracy is 68.6%, a 1.2 pp change from FP32.*

## 7. Severity Estimation

Public disease datasets used here label identity, not severity. Following the intended PS1 capability, we estimate severity on the device from the image itself. OpenCV is used to segment the leaf (HSV and Lab colour cues) and the lesion pixels on that leaf. The lesion-area ratio is then mapped to four tiers:

| Tier | Lesion-area ratio | How it is used |
| --- | --- | --- |
| Healthy | < 5% | Shown as a healthy or very lightly affected leaf. |
| Mild | 5% to < 20% | Advisory stresses monitoring and prevention. |
| Moderate | 20% to < 45% | Advisory stresses timely intervention at label dose. |
| Severe | ≥ 45% | Automatically escalated to the KVK banner, in addition to the advisory card. |

*Table 6. Severity tiers computed from diseased pixels divided by leaf area.*

The app draws a contour overlay (leaf in green, lesions in red) and prints the tier and lesion-area percentage on the image so the farmer can see what the estimate is based on.

![Figure 3. Severity overlays: green outlines the leaf, red marks lesion pixels; the tier and lesion-area percentage are printed on the image.](../report/figures/severity_examples.jpg)

*Figure 3. Severity overlays: green outlines the leaf, red marks lesion pixels; the tier and lesion-area percentage are printed on the image.*

## 8. Four-Language Offline Knowledge Base and Advisory

Advice is not generated freely by a language model. It is looked up from a curated offline knowledge base of 74 cards (`advisory/kb.json`). Each card is stored in English, Hindi, Telugu and Punjabi and contains the disease or pest name, a short description of what the farmer is seeing, immediate action, prevention, and India-region notes. Wheat, rice and sugarcane cards emphasise the relevant growing belts.

Chemical recommendations, where present, are limited to CIBRC-approved products and always direct the user to the label dose. The knowledge base includes a standing disclaimer that the assistant is decision support, not a government prescription. If no exact card is found, a conservative fallback is shown rather than invented text. This is how treatment, prevention and region-specific guidance are delivered in Phase 1, fully offline.

## 9. Llama 3.2 1B Instruct and ExecuTorch — Status

PS1 requires a model from the Llama family for the advisory or reasoning component, deployed on-device with ExecuTorch as the reference runtime. We have prepared that path and state its present status honestly.

- **Intended model and runtime**: Meta Llama 3.2 1B Instruct, exported to an INT8 / XNNPACK ExecuTorch `.pte` (script: `advisory/setup_executorch_llama.sh`).
- **How it will be used**: `advisory/runner.py` may only *rephrase* the already-matched knowledge-base card in the selected language. The prompt forbids adding any pesticide, dose or product that is not already in the card.
- **What is in this Phase 1 submission**: the export script, the grounded runner, and the four-language knowledge base. The gated Llama weights and the `.pte` are not included in the repository (they are large and licence-restricted and must not be redistributed).
- **What the Phase 1 phone demo uses**: the curated knowledge base, which already returns complete offline advice in all four languages when the `.pte` is absent.
- **Expected resource need (published Arm ExecuTorch reference for this 1B INT8 build, not a measurement of ours)**: about 1.76 GB model size and about 2.07 GB peak RAM on a Raspberry Pi 5 with 16 GB memory. A typical 4 GB phone should keep using the knowledge-base path.
- **Next phase**: export the `.pte`, load it on the Arm target, and measure Llama latency, RAM and power. Vision and Llama will be run sequentially so they do not compete for memory.

If a Hailo accelerator is introduced later, the two pipelines will remain separate, as required: the vision model would run through HailoRT on the Hailo NPU, and Llama would run through ExecuTorch on the Arm CPU. The Phase 1 demo does not use Hailo; a 100-image calibration set and a compile script are included so that path can be taken up in the next phase.

## 10. Uncertainty Handling and KVK Escalation

The assistant is designed to withhold a confident spray recommendation when it should not be trusted. A case is escalated when any of the following holds: softmax confidence below 0.45, prediction entropy above 3.2, a top-2 margin below 0.08, or a Severe lesion-area tier. Mycotoxin-relevant diagnoses such as Fusarium head blight are also treated as cases for human review.

On escalation the app shows a clear banner asking the farmer to take the photo to the nearest Krishi Vigyan Kendra, State Agricultural University or cane officer before spraying, and not to guess a chemical. This is part of the on-device application, not a cloud service.

## 11. Arm Device Deployment

The official Phase 1 hardware is an Arm-based Android smartphone, which is an accepted platform for this problem statement. The inference server (Python, ONNX Runtime) runs in Termux and serves a lightweight local web app at 127.0.0.1, opened in the phone browser. The user interface has no CDN and makes no network calls, so the system works in airplane mode.

- **Input**: take a photo with the camera, or choose one from the gallery.
- **Output**: original image and severity overlay, predicted class, confidence, lesion-area percentage, severity tier, inference time, and the advisory card in the selected language.
- **Escalation**: a red KVK banner for uncertain or severe cases.
- **Languages**: English, Hindi, Telugu and Punjabi, switchable on the same result.
- **Packaging**: the INT8 ONNX model, labels, knowledge base and application code are stored on the device (`models/android/`, `advisory/`, `app/`).

A laptop copy of the same Flask app is available for development (`run_local.sh` / `run_local.bat`). Performance numbers reported as Arm results below were measured on the phone, not on a development PC. A Raspberry Pi 5, with or without a Hailo AI HAT+, is a planned Phase 2 option and is not required for this Phase 1 demo.

## 12. Results

Accuracy is reported on held-out test data. INT8 is the model deployed on the phone. We report top-1 accuracy and macro-F1 (which summarises per-class precision and recall). A crop-group confusion matrix is included so that error patterns can be inspected. Separate per-class precision and recall tables, and on-device RAM and power, will be measured and reported in the next phase rather than estimated here.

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

*Table 7. FP32 vs INT8 accuracy on the evaluation sets defined in Section 4. The Corn and Fruits / vegetables slices include PlantDoc field images; the pest set includes the IP102 official test. Overall top-3 accuracy (FP32): 82.8%.*

For reference, Table 8 breaks the overall test set down by crop group. It has no PlantDoc field images and no IP102 official-test images, so the Corn, Fruits / vegetables and Pests counts differ from Table 7.

| Group (overall test) | Images | FP32 top-1 | INT8 top-1 | Δ (pp) | INT8 macro-F1 |
| --- | --- | --- | --- | --- | --- |
| Wheat | 853 | 76.1% | **73.0%** | -3.0 | 15.6% |
| Rice | 917 | 87.4% | **82.8%** | -4.6 | 26.1% |
| Sugarcane | 340 | 87.9% | **85.9%** | -2.1 | 48.0% |
| Corn | 504 | 90.9% | **91.1%** | +0.2 | 30.3% |
| Fruits / vegetables | 6,292 | 87.0% | **86.9%** | -0.1 | 36.4% |
| Insect pests | 5,411 | 42.7% | **41.1%** | -1.7 | 23.6% |

*Table 8. Overall test set by crop group, FP32 vs INT8.*

![Figure 4. Top-1 accuracy by test split, FP32 versus deployed INT8.](../report/figures/accuracy_fp32_vs_int8.png)

*Figure 4. Top-1 accuracy by test split, FP32 versus deployed INT8.*

Quantisation cuts model size by 3.5× while overall accuracy drops by only about one point. The confusion matrix shows that crop groups are rarely confused with each other; most errors are between diseases of the same crop and between visually similar pests.

![Figure 5. Confusion matrix collapsed to crop groups (FP32, overall test). The millet row is empty because millet data is planned for the next phase.](../results/confusion_matrix_groups.png)

*Figure 5. Confusion matrix collapsed to crop groups (FP32, overall test). The millet row is empty because millet data is planned for the next phase.*

| Metric | Phase 1 result |
| --- | --- |
| Vision model | MobileNetV2, INT8 ONNX, 167 classes |
| Model size | 2.82 MB INT8 (FP32: 9.72 MB) |
| Vision inference latency (Arm Android phone) | ~28–30 ms per image, measured in the running app |
| On-device RAM (Arm phone) | To be measured in the next phase (scripts/measure_phone.py) |
| On-device power (Arm phone) | To be measured in the next phase (scripts/measure_phone.py) |
| Llama 3.2 1B latency / RAM / power | To be measured in the next phase, after the ExecuTorch .pte is loaded on the Arm target |
| Network required | None (airplane mode) |
| Languages | English, Hindi, Telugu, Punjabi |

*Table 9. Deployment and performance summary. Unmeasured Arm metrics are left to the next phase.*

Usability of the complete application was checked in the offline phone demo: a user can capture or select a photo, read the class, confidence and severity overlay, switch among the four languages, and see the KVK banner when the gate is triggered — all without a network connection.

## 13. Limitations and Future Work

We are explicit about what Phase 1 does not yet do well, and what will be taken up next.

- **Field photographs**. Accuracy on the held-out PlantDoc field set is 20.3% INT8, well below lab-image accuracy. More labelled Indian field photos, followed by fine-tuning, are the main need.
- **Pest recognition**. Top-1 accuracy across 102 IP102 classes is 41.1%. Confusions remain among visually similar insects.
- **Millets** are not yet covered, because a usable millet dataset could not be obtained.
- **Llama 3.2 1B** is prepared as an ExecuTorch path but is not yet loaded on the phone; Phase 1 advice is the grounded knowledge base.
- **Short training**. The vision model was trained for only 3 epochs under a 22-minute CPU budget (Section 5). Longer training on a GPU, with validation on the full split each epoch, is expected to raise accuracy, especially for pests and wheat.
- **RAM and power** on the Arm phone, and a full end-to-end pipeline time that includes optional Llama generation, will be measured in the next phase. `scripts/measure_phone.py` is included for this: in Termux it records inference latency, process RAM (VmRSS / VmHWM from /proc/self/status) and battery current from `termux-battery-status`, and writes `results/phone_measure.json`.
- **Raspberry Pi 5 + Hailo AI HAT+** remains a field-kiosk option: the HEF calibration set is ready, and the two pipelines will be documented separately if that hardware is used.
- **Wheat macro-F1** is low relative to top-1 accuracy, which points to uneven per-class performance inside the wheat group and is a target for more balanced data and training.

## 14. References

- Hughes & Salathé, PlantVillage; Singh et al., PlantDoc (2020); Wu et al., IP102 (CVPR 2019).
- Sethy et al., Rice leaf disease images (India), Mendeley Data.
- Daphal & Koli, Sugarcane leaf disease dataset (Maharashtra), Mendeley Data.
- Ma (2024), Wheat dataset, Zenodo; Qian et al. (2025), GDFC-YOLO, Agriculture 15:1526.
- Sandler et al., MobileNetV2 (CVPR 2018); ONNX Runtime quantisation; Meta Llama 3.2; PyTorch ExecuTorch; Hailo Dataflow Compiler.
