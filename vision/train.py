#!/usr/bin/env python3
"""CPU-optimized 2-stage MobileNetV2 training + ONNX / INT8 export + evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

ROOT = Path("/workspace/bharat_arm_ps1")
DATA = ROOT / "data" / "unified"
REPO = ROOT / "bharat-ai-soc-ps1"
MODELS = REPO / "models"
RESULTS = REPO / "results"
CALIB = MODELS / "hailo_calib"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
INPUT_SIZE = 224
SEED = 42
TIME_BUDGET_SEC = 22 * 60  # leave time for export + eval inside ~25 min train window

PRIORITY = {"Wheat", "Rice", "Sugarcane"}
HIGH = {"Wheat", "Rice", "Sugarcane", "Corn", "Millets"}


def set_seed(s=SEED):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def read_csv(p: Path):
    if not p.exists():
        return []
    with p.open() as f:
        return list(csv.DictReader(f))


def crop_of(label: str) -> str:
    return "Pests" if label.startswith("Pest___") else label.split("___", 1)[0]


class LeafDataset(Dataset):
    def __init__(self, rows, labels, train=False, cache_dir=None):
        self.rows = rows
        self.labels = labels
        self.stoi = {l: i for i, l in enumerate(labels)}
        self.train = train
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.6, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.3, 0.3, 0.2, 0.05),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(INPUT_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

    def _cached(self, path: str) -> Image.Image:
        src = Path(path)
        if not self.cache_dir:
            return Image.open(src).convert("RGB")
        h = hashlib.md5(path.encode("utf-8", errors="replace")).hexdigest()[:16]
        dst = self.cache_dir / f"{h}_{src.stem[:40]}.jpg"
        if not dst.exists():
            try:
                im = Image.open(src).convert("RGB")
                im = im.resize((256, 256), Image.BILINEAR)
                im.save(dst, quality=90)
            except Exception:
                im = Image.new("RGB", (256, 256), (0, 0, 0))
                im.save(dst, quality=90)
        return Image.open(dst).convert("RGB")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = self._cached(r["path"])
        x = self.tf(im)
        y = self.stoi[r["label"]]
        return x, y


def sample_weights(rows):
    """Upsample priority crops; cap influence of huge PlantVillage classes."""
    by_lab = Counter(r["label"] for r in rows)
    w = []
    for r in rows:
        g = r.get("group") or ("Pests" if r["label"].startswith("Pest___") else "Fruits_Vegetables_Others")
        n = by_lab[r["label"]]
        # base: inverse square-root frequency
        base = 1.0 / max(n, 1) ** 0.5
        if g in PRIORITY:
            base *= 3.2
        elif g in {"Corn", "Millets"}:
            base *= 2.0
        elif g == "Pests":
            # cereal pests a bit higher
            pest = r["label"].lower()
            if any(k in pest for k in ("rice", "wheat", "corn", "borer", "hopper", "aphid", "army", "cutworm")):
                base *= 1.6
            else:
                base *= 1.1
        else:
            base *= 0.9
        w.append(base)
    return w


def build_model(n_classes):
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.last_channel, n_classes)
    return m


def freeze_backbone(model, train_last_blocks=0):
    for p in model.features.parameters():
        p.requires_grad = False
    if train_last_blocks:
        # features is a Sequential of inverted residuals
        blocks = list(model.features.children())
        for b in blocks[-train_last_blocks:]:
            for p in b.parameters():
                p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True


def run_epoch(model, loader, opt, device, scaler=None, train=True):
    model.train(train)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if train:
            opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = ce(logits, y)
        if train:
            loss.backward()
            opt.step()
        loss_sum += float(loss.item()) * y.size(0)
        pred = logits.argmax(1)
        correct += int((pred == y).sum().item())
        total += y.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps, top3 = [], [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        prob = torch.softmax(logits, 1)
        pred = prob.argmax(1).cpu().numpy()
        t3 = torch.topk(prob, k=min(3, prob.size(1)), dim=1).indices.cpu().numpy()
        ys.append(y.numpy())
        ps.append(pred)
        top3.append(t3)
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    t3 = np.concatenate(top3)
    top3_acc = float(np.mean([yi in t3i for yi, t3i in zip(y, t3)]))
    return y, p, top3_acc


def metrics(y, p, labels, top3_acc=None):
    return {
        "n": int(len(y)),
        "top1": float(accuracy_score(y, p)) if len(y) else None,
        "top3": float(top3_acc) if top3_acc is not None else None,
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)) if len(y) else None,
    }


def group_metrics(rows, y, p, labels):
    stoi = {l: i for i, l in enumerate(labels)}
    # map index back
    out = {}
    groups = defaultdict(lambda: {"y": [], "p": []})
    for r, yi, pi in zip(rows, y, p):
        g = r.get("group") or "Fruits_Vegetables_Others"
        groups[g]["y"].append(yi)
        groups[g]["p"].append(pi)
    for g, d in groups.items():
        yy, pp = np.array(d["y"]), np.array(d["p"])
        out[g] = {
            "n": int(len(yy)),
            "top1": float(accuracy_score(yy, pp)),
            "macro_f1": float(f1_score(yy, pp, average="macro", zero_division=0)),
        }
    return out


def export_onnx(model, path, opset=13):
    model.eval()
    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model.cpu(), dummy, str(path),
        input_names=["input"], output_names=["logits"],
        opset_version=opset,
        dynamo=False,
    )
    return path


def quantize_onnx(fp32, int8, calib_images, labels_rows):
    from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = str(fp32).replace(".onnx", "_prep.onnx")
    quant_pre_process(str(fp32), pre)

    class Reader(CalibrationDataReader):
        def __init__(self, paths, n=100):
            self.paths = paths[:n]
            self.i = 0
            self.tf = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(INPUT_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

        def get_next(self):
            if self.i >= len(self.paths):
                return None
            p = self.paths[self.i]
            self.i += 1
            im = Image.open(p).convert("RGB")
            x = self.tf(im).unsqueeze(0).numpy()
            return {"input": x}

    reader = Reader(calib_images, 100)
    quantize_static(
        pre, str(int8), reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )


def main():
    t0 = time.time()
    set_seed()
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    CALIB.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)

    train_rows = read_csv(DATA / "train.csv")
    val_rows = read_csv(DATA / "val.csv")
    test_rows = read_csv(DATA / "test.csv")
    assert train_rows, "train.csv missing — run prepare_datasets.py first"

    labels = sorted({r["label"] for r in train_rows + val_rows + test_rows
                     + read_csv(DATA / "test_field_plantdoc.csv")
                     + read_csv(DATA / "test_pest.csv")})
    # only keep labels seen in train (eval rows with unseen labels skipped later)
    train_labels = sorted({r["label"] for r in train_rows})
    labels = train_labels
    n_classes = len(labels)
    (MODELS / "labels.json").write_text(json.dumps({"labels": labels}, indent=2))
    (REPO / "vision" / "labels.json").write_text(json.dumps({"labels": labels}, indent=2))
    print(f"{n_classes} classes, train={len(train_rows)} val={len(val_rows)}")

    cache = DATA / "cache_224"
    # Lazy on-disk 256px cache inside LeafDataset. Do NOT pre-cache the full
    # 80k+ train set — that would consume the 22-minute budget before step 1.
    train_ds = LeafDataset(train_rows, labels, True, cache)
    # Cap in-training validation so each epoch stays fast; full splits are
    # evaluated after the time budget, outside maybe_stop().
    val_cap_rows = val_rows
    if len(val_rows) > 2000:
        by = defaultdict(list)
        for r in val_rows:
            by[r["label"]].append(r)
        val_cap_rows, i = [], 0
        while len(val_cap_rows) < 2000 and by:
            keys = list(by.keys())
            k = keys[i % len(keys)]
            if by[k]:
                val_cap_rows.append(by[k].pop())
            else:
                del by[k]
            i += 1
        print(f"val during training capped to {len(val_cap_rows)} / {len(val_rows)}")
    val_ds = LeafDataset(val_cap_rows, labels, False, cache)
    weights = torch.as_tensor(sample_weights(train_rows), dtype=torch.double)
    sampler = WeightedRandomSampler(weights, num_samples=min(len(train_rows), 18000), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=64, sampler=sampler, num_workers=2,
                              pin_memory=False, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2)

    device = torch.device("cpu")
    model = build_model(n_classes)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    # Training clock starts after model/download/setup. Eval + ONNX export run after.
    t_train = time.time()

    def maybe_stop():
        return (time.time() - t_train) > TIME_BUDGET_SEC

    # Stage 1: classifier only
    freeze_backbone(model, 0)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-3, weight_decay=1e-4)
    print("=== Stage 1: frozen backbone ===")
    for epoch in range(2):
        if maybe_stop():
            print("time budget reached before stage1 epoch", epoch)
            break
        tr_loss, tr_acc = run_epoch(model, train_loader, opt, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader, opt, device, train=False)
        history["train_loss"].append(tr_loss); history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss); history["val_acc"].append(va_acc)
        print(f"S1 e{epoch+1} train {tr_acc:.3f}/{tr_loss:.3f} val {va_acc:.3f}/{va_loss:.3f} ({time.time()-t0:.0f}s)")

    # Stage 2: unfreeze last 6 feature blocks (includes last inverted residuals + conv)
    freeze_backbone(model, 6)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-4, weight_decay=1e-4)
    print("=== Stage 2: fine-tune last blocks ===")
    best_val, best_state = -1, None
    for epoch in range(4):
        if maybe_stop():
            print("time budget reached at stage2 epoch", epoch)
            break
        tr_loss, tr_acc = run_epoch(model, train_loader, opt, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader, opt, device, train=False)
        history["train_loss"].append(tr_loss); history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss); history["val_acc"].append(va_acc)
        print(f"S2 e{epoch+1} train {tr_acc:.3f}/{tr_loss:.3f} val {va_acc:.3f}/{va_loss:.3f} ({time.time()-t0:.0f}s)")
        if va_acc > best_val:
            best_val = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)

    pt_path = MODELS / "crop_pest_vision.pt"
    torch.save({"state_dict": model.state_dict(), "labels": labels, "arch": "mobilenet_v2"}, pt_path)
    print("saved", pt_path)

    # Curves
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["train_loss"], label="train"); ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].legend(); ax[0].grid(True, alpha=0.3)
    ax[1].plot(history["train_acc"], label="train"); ax[1].plot(history["val_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].legend(); ax[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "training_curves.png", dpi=140)
    plt.close()

    def eval_csv(name, path):
        rs = [r for r in read_csv(path) if r["label"] in set(labels) and Path(r["path"]).exists()]
        if not rs:
            return None
        ds = LeafDataset(rs, labels, False, cache)
        ld = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)
        y, p, t3 = predict(model, ld, device)
        m = metrics(y, p, labels, t3)
        m["by_group"] = group_metrics(rs, y, p, labels)
        m["name"] = name
        # confusion for overall test only (can be large)
        return m, y, p, rs

    report = {"train_seconds": time.time() - t0, "n_classes": n_classes,
              "history": history, "best_val_acc": best_val, "splits": {}}
    # Overall + domain + crop groups
    eval_targets = [
        ("test_overall", DATA / "test.csv"),
        ("test_plantvillage", DATA / "test_plantvillage.csv"),
        ("test_field_plantdoc", DATA / "test_field_plantdoc.csv"),
        ("test_pest", DATA / "test_pest.csv"),
        ("test_Wheat", DATA / "test_Wheat.csv"),
        ("test_Rice", DATA / "test_Rice.csv"),
        ("test_Sugarcane", DATA / "test_Sugarcane.csv"),
        ("test_Corn", DATA / "test_Corn.csv"),
        ("test_Millets", DATA / "test_Millets.csv"),
        ("test_Fruits_Vegetables_Others", DATA / "test_Fruits_Vegetables_Others.csv"),
        ("val", DATA / "val.csv"),
    ]
    overall_yp = None
    for name, path in eval_targets:
        out = eval_csv(name, path)
        if not out:
            report["splits"][name] = {"n": 0, "note": "empty or missing"}
            continue
        m, y, p, rs = out
        report["splits"][name] = m
        print(f"{name}: n={m['n']} top1={m['top1']:.3f} top3={m['top3']:.3f} macroF1={m['macro_f1']:.3f}")
        if name == "test_overall":
            overall_yp = (y, p, rs)

    # Domain accuracy bar plot
    fig, ax = plt.subplots(figsize=(10, 4.5))
    keys, vals = [], []
    for k in ["test_Wheat", "test_Rice", "test_Sugarcane", "test_Corn",
              "test_Millets", "test_Fruits_Vegetables_Others", "test_pest",
              "test_plantvillage", "test_field_plantdoc", "test_overall"]:
        m = report["splits"].get(k) or {}
        if m.get("top1") is not None:
            keys.append(k.replace("test_", ""))
            vals.append(m["top1"] * 100)
    ax.bar(keys, vals, color="#2e7d32")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title("Accuracy by crop / domain test split")
    ax.set_ylim(0, 100)
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(RESULTS / "accuracy_by_domain.png", dpi=140)
    plt.close()

    if overall_yp:
        y, p, rs = overall_yp
        # collapse confusion to groups for readability
        groups = ["Wheat", "Rice", "Sugarcane", "Corn", "Millets", "Fruits_Vegetables_Others", "Pests"]
        def gname(lab):
            if lab.startswith("Pest___"):
                return "Pests"
            c = lab.split("___", 1)[0]
            if c in {"Wheat", "Rice", "Sugarcane", "Corn", "Millets"}:
                return c
            if c in {"PearlMillet", "Sorghum", "FingerMillet"}:
                return "Millets"
            return "Fruits_Vegetables_Others"
        gy = [gname(labels[i]) for i in y]
        gp = [gname(labels[i]) for i in p]
        cm = confusion_matrix(gy, gp, labels=groups)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(cm, cmap="Greens")
        ax.set_xticks(range(len(groups))); ax.set_yticks(range(len(groups)))
        ax.set_xticklabels(groups, rotation=30, ha="right"); ax.set_yticklabels(groups)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8)
        ax.set_title("Confusion matrix (collapsed crop groups)")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(RESULTS / "confusion_matrix_groups.png", dpi=140)
        plt.close()

    # Export FP32 ONNX
    print("Exporting ONNX...")
    model.cpu()
    fp32 = MODELS / "crop_pest_vision_fp32.onnx"
    export_onnx(model, fp32)
    print("exported", fp32, "bytes", fp32.stat().st_size)

    # Calibration images: 100 diverse (priority crops first)
    cand = []
    for r in val_rows + train_rows:
        cand.append(r)
    # unique paths, prefer priority
    cand.sort(key=lambda r: (0 if r.get("group") in PRIORITY else 1 if r.get("group") in HIGH else 2))
    seen, calib = set(), []
    for r in cand:
        if r["path"] in seen:
            continue
        seen.add(r["path"])
        calib.append(r["path"])
        if len(calib) >= 100:
            break
    for i, p in enumerate(calib):
        try:
            im = Image.open(p).convert("RGB").resize((224, 224))
            im.save(CALIB / f"calib_{i:03d}.jpg", quality=92)
        except Exception:
            pass
    print("calib images", len(list(CALIB.glob("*.jpg"))))

    int8 = MODELS / "crop_pest_vision_int8.onnx"
    int8_metrics = {}
    try:
        print("INT8 PTQ...")
        quantize_onnx(fp32, int8, calib, train_rows)
        print("int8", int8, "bytes", int8.stat().st_size)
        # Compare FP32 vs INT8 on a sample of test images
        import onnxruntime as ort
        sess_f = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
        sess_i = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
        tf = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        sample = [r for r in test_rows if r["label"] in set(labels) and Path(r["path"]).exists()][:400]
        y_true, pf, pi = [], [], []
        t_f, t_i = [], []
        stoi = {l: i for i, l in enumerate(labels)}
        for r in sample:
            try:
                x = tf(Image.open(r["path"]).convert("RGB")).unsqueeze(0).numpy()
            except Exception:
                continue
            t1 = time.perf_counter(); of = sess_f.run(None, {"input": x})[0]; t_f.append(time.perf_counter()-t1)
            t1 = time.perf_counter(); oi = sess_i.run(None, {"input": x})[0]; t_i.append(time.perf_counter()-t1)
            y_true.append(stoi[r["label"]]); pf.append(int(of.argmax())); pi.append(int(oi.argmax()))
        int8_metrics = {
            "n": len(y_true),
            "fp32_top1": float(accuracy_score(y_true, pf)) if y_true else None,
            "int8_top1": float(accuracy_score(y_true, pi)) if y_true else None,
            "fp32_ms_mean": float(np.mean(t_f)*1000) if t_f else None,
            "int8_ms_mean": float(np.mean(t_i)*1000) if t_i else None,
            "fp32_bytes": fp32.stat().st_size,
            "int8_bytes": int8.stat().st_size if int8.exists() else None,
        }
        print("INT8 vs FP32", int8_metrics)
    except Exception as e:
        int8_metrics = {"error": repr(e)}
        print("INT8 quantization failed:", e)

    report["int8"] = int8_metrics
    report["model_files"] = {
        "pt": str(pt_path),
        "fp32_onnx": str(fp32),
        "int8_onnx": str(int8) if int8.exists() else None,
    }
    report["elapsed_seconds"] = time.time() - t0
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2))
    # copy dataset summary if present
    src = DATA / "dataset_summary_raw.json"
    if src.exists():
        (RESULTS / "dataset_summary.json").write_text(src.read_text())
    print("DONE in", report["elapsed_seconds"], "s")


if __name__ == "__main__":
    main()
