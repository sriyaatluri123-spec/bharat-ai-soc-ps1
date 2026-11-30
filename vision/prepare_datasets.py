#!/usr/bin/env python3
"""Build a unified train/val/test index from all acquired PS1 datasets.

Priority crops (higher sampling weight later): Wheat, Rice, Sugarcane, then Corn,
then fruits/vegetables, millets if present, and IP102 pests (cereal pests first).
"""
from __future__ import annotations

import csv
import json
import random
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path("/workspace/bharat_arm_ps1")
DATA = ROOT / "data"
REPO = ROOT / "bharat-ai-soc-ps1"
OUT = DATA / "unified"
CACHE = OUT / "cache_224"
RNG = random.Random(42)

# PlantDoc official names -> PlantVillage-style labels (only confident mappings)
PLANTDOC_MAP = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry___healthy",
    "Corn Gray leaf spot": "Corn___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn___Common_rust",
    "Peach leaf": "Peach___healthy",
    "Potato leaf": "Potato___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Soybean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

PRIORITY_CROPS = {"Wheat", "Rice", "Sugarcane"}
HIGH_CROPS = {"Wheat", "Rice", "Sugarcane", "Corn"}

# IP102 0-based ids that primarily affect rice, wheat, sugarcane, maize / general field pests
CEREAL_PEST_IDS = set(range(0, 36))  # 1-36 in classes.txt (rice, soil, corn, wheat)


def slug_label(crop: str, disease: str) -> str:
    disease = re.sub(r"\s+", "_", disease.strip())
    disease = re.sub(r"[^A-Za-z0-9_,\-\(\)]+", "_", disease)
    return f"{crop}___{disease}"


def crop_group(label: str) -> str:
    if label.startswith("Pest___"):
        return "Pests"
    crop = label.split("___", 1)[0]
    if crop == "Wheat":
        return "Wheat"
    if crop == "Rice":
        return "Rice"
    if crop == "Sugarcane":
        return "Sugarcane"
    if crop in {"Corn", "Maize"}:
        return "Corn"
    if crop in {"PearlMillet", "Sorghum", "FingerMillet", "Millet"}:
        return "Millets"
    return "Fruits_Vegetables_Others"


def iter_images(folder: Path):
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXT and not p.name.startswith("."):
            yield p


def add(rows, path, label, source, split_hint=None, domain="lab"):
    if path is None or not Path(path).exists():
        return
    rows.append({
        "path": str(Path(path).resolve()),
        "label": label,
        "source": source,
        "split_hint": split_hint or "",
        "domain": domain,
        "group": crop_group(label),
    })


def collect_plantvillage(rows):
    root = DATA / "plantvillage" / "Plant_leave_diseases_dataset_without_augmentation"
    if not root.exists():
        print("SKIP PlantVillage (not extracted)")
        return
    n = 0
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        if d.name.lower().startswith("background"):
            continue
        for img in iter_images(d):
            add(rows, img, d.name, "PlantVillage", domain="lab")
            n += 1
    print(f"PlantVillage: {n} images")


def collect_plantdoc(rows):
    # Possible extract layouts
    candidates = [
        DATA / "plantdoc" / "PlantDoc-Dataset-master",
        DATA / "plantdoc",
    ]
    root = None
    for c in candidates:
        if (c / "train").exists() or (c / "TEST").exists() or (c / "test").exists():
            root = c
            break
        # sometimes images are at repo root
        if any(p.is_dir() and (p / "").exists() for p in c.glob("*")) and list(c.glob("**/train")):
            root = next(p.parent for p in c.glob("**/train") if p.is_dir())
            break
    if root is None:
        # last chance: find a folder containing train/ and test/
        hits = list((DATA / "plantdoc").glob("**/train"))
        if hits:
            root = hits[0].parent
    if root is None:
        print("SKIP PlantDoc (not extracted yet)")
        return
    n = 0
    for split_name in ("train", "TRAIN", "test", "TEST", "val", "VAL"):
        split_dir = root / split_name
        if not split_dir.exists():
            continue
        hint = "test" if split_name.lower() == "test" else ("train" if split_name.lower() == "train" else "val")
        for d in sorted(split_dir.iterdir()):
            if not d.is_dir():
                continue
            label = PLANTDOC_MAP.get(d.name)
            if label is None:
                # keep as field-specific class rather than drop
                label = d.name.replace(" ", "_")
                if "___" not in label:
                    label = f"Field___{label}"
            for img in iter_images(d):
                add(rows, img, label, "PlantDoc", split_hint=hint, domain="field")
                n += 1
    print(f"PlantDoc: {n} images from {root}")


def _hf_class_names(parquet_path: Path, feature="label"):
    """Read ClassLabel names from Hugging Face parquet schema metadata."""
    import json
    import pyarrow.parquet as pq
    md = pq.ParquetFile(parquet_path).schema_arrow.metadata or {}
    for k, v in md.items():
        vs = v.decode() if isinstance(v, (bytes, bytearray)) else v
        try:
            feat = json.loads(vs).get("info", {}).get("features", {})
        except Exception:
            continue
        node = feat
        for part in feature.split("."):
            node = (node or {}).get(part, {})
        names = node.get("names")
        if not names and isinstance(node.get("feature"), dict):
            names = node["feature"].get("names")
        if isinstance(names, dict):
            return {int(i): str(n) for i, n in names.items()}
        if isinstance(names, list) and names:
            return {i: str(n) for i, n in enumerate(names)}
    return {}


def _resize_rgb(im: Image.Image, max_side=512) -> Image.Image:
    w, h = im.size
    if max(w, h) <= max_side:
        return im.convert("RGB")
    scale = max_side / float(max(w, h))
    return im.convert("RGB").resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)


def _extract_pil(img):
    from io import BytesIO
    if img is None:
        return None
    if hasattr(img, "save") and hasattr(img, "convert"):
        return img.convert("RGB")
    data = None
    if isinstance(img, dict):
        data = img.get("bytes") or img.get("image")
        if data is None and img.get("path") and Path(str(img["path"])).exists():
            data = Path(str(img["path"])).read_bytes()
    elif isinstance(img, (bytes, bytearray)):
        data = bytes(img)
    if not data:
        return None
    return Image.open(BytesIO(data)).convert("RGB")


def _materialize_parquets(pqs, dest_root: Path, label_fn, source, max_per_class=1200, split_fn=None):
    """Stream parquet files in small batches, resize to 512px, reuse cache if present."""
    dest_root = Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    rows_out = []
    counts = Counter()
    for img in iter_images(dest_root):
        label = img.parent.name
        counts[label] += 1
        rows_out.append((img, label, ""))
    if sum(counts.values()) >= 80:
        print(f"  reusing {sum(counts.values())} already-materialized JPEGs under {dest_root}")
        return rows_out, len(rows_out)

    import pyarrow.parquet as pq
    for f in pqs:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=8):
            df = batch.to_pandas()
            for _, rec in df.iterrows():
                label = label_fn(rec)
                if not label or counts[label] >= max_per_class:
                    continue
                try:
                    im = _extract_pil(rec["image"] if "image" in rec else rec.get("image"))
                    if im is None:
                        continue
                    im = _resize_rgb(im, 512)
                    out_dir = dest_root / label
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out = out_dir / f"{source}_{counts[label]:06d}.jpg"
                    im.save(out, quality=90)
                    hint = ""
                    if split_fn:
                        try:
                            hint = split_fn(rec) or ""
                        except Exception:
                            hint = ""
                    rows_out.append((out, label, hint))
                    counts[label] += 1
                except Exception:
                    continue
            del df
    return rows_out, len(rows_out)


def _save_parquet_images(table, dest_root: Path, label_fn, source, domain="field", max_per_class=1200):
    """Back-compat wrapper: materialize an already-loaded table."""
    dest_root = Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    rows_out = []
    counts = Counter()
    try:
        df = table.to_pandas()
    except Exception:
        df = table.to_pandas()
    n = 0
    for _, rec in df.iterrows():
        label = label_fn(rec)
        if not label or counts[label] >= max_per_class:
            continue
        try:
            im = _extract_pil(rec["image"] if "image" in rec else rec.get("image"))
            if im is None:
                continue
            im = _resize_rgb(im, 512)
            out_dir = dest_root / label
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"{source}_{n:06d}.jpg"
            im.save(out, quality=90)
            rows_out.append((out, label))
            counts[label] += 1
            n += 1
        except Exception:
            continue
    return rows_out, n


def collect_rice(rows):
    n = 0
    # 1) India Sethy 4-class (Bacterial blight, Blast, Brownspot, Tungro) — no healthy
    sethy = DATA / "rice" / "india_sethy"
    pq_files = list(sethy.glob("**/*.parquet"))
    if pq_files:
        names = _hf_class_names(pq_files[0]) or {
            0: "Bacterial_blight", 1: "Blast", 2: "Brown_spot", 3: "Tungro",
        }

        def lab(rec):
            raw = rec["label"] if "label" in rec else rec.get("label")
            if isinstance(raw, (int, float)) or (isinstance(raw, str) and str(raw).isdigit()):
                name = names.get(int(raw), str(raw))
            else:
                name = str(raw)
            name = (name.replace(" ", "_")
                    .replace("Bacterialblight", "Bacterial_blight")
                    .replace("Brownspot", "Brown_spot"))
            return slug_label("Rice", name)

        material, c = _materialize_parquets(
            pq_files, DATA / "rice" / "materialized_sethy", lab, "SethyIndia", max_per_class=1600)
        for item in material:
            p, label = item[0], item[1]
            add(rows, p, label, "Rice_Sethy_India", domain="field")
            n += 1
        print(f"Rice Sethy India: {c}")

    # 2) Raw bacterial/fungal incl. healthy + field classes (labels are ClassLabel ints)
    raw_pqs = list((DATA / "rice" / "bacterial_fungal").glob("raw/**/*.parquet"))
    if raw_pqs:
        names = _hf_class_names(raw_pqs[0]) or {}
        fallback = {
            0: "Bacterial_Leaf_Blight", 1: "Brown_Spot", 2: "healthy",
            3: "Leaf_Blast", 4: "Leaf_scald", 5: "Narrow_Brown_Leaf_Spot",
            6: "Rice_Hispa", 7: "Sheath_Blight",
        }
        if not names:
            names = fallback

        def lab2(rec):
            raw = rec["label"]
            if isinstance(raw, (int, float)) or (isinstance(raw, str) and str(raw).isdigit()):
                name = names.get(int(raw), fallback.get(int(raw), str(raw)))
            else:
                name = str(raw)
            name = name.replace(" ", "_")
            name = name.replace("Healthy_Rice_Leaf", "healthy").replace("Healthy_rice_leaf", "healthy")
            name = name.replace("Bacterial_Leaf_Blight", "Bacterial_blight")
            name = name.replace("Brown_Spot", "Brown_spot").replace("Leaf_Blast", "Blast")
            return slug_label("Rice", name)

        material, c = _materialize_parquets(
            raw_pqs, DATA / "rice" / "materialized_raw", lab2, "RiceBF", max_per_class=800)
        for item in material:
            p, label = item[0], item[1]
            add(rows, p, label, "Rice_BacterialFungal_Raw", domain="field")
            n += 1
        print(f"Rice bacterial/fungal raw: {c}")
    if n == 0:
        print("SKIP Rice (parquets not ready)")
    else:
        print(f"Rice total materialized: {n}")


def collect_sugarcane(rows):
    n = 0
    # Yaswanth 5-class (Healthy/Mosaic/RedRot/Rust/Yellow) is the balanced public set.
    # Mendeley Daphal & Koli Maharashtra mirror here is a smaller 3-class high-res subset
    # (Normal leaf, Red rot, White leaf). Use BOTH; labels are ClassLabel ints.
    jobs = [
        (DATA / "sugarcane" / "mendeley_hf", "Sugarcane_Mendeley_Maharashtra", 400),
        (DATA / "sugarcane" / "yaswanth_hf", "Sugarcane_Yaswanth", 800),
    ]
    for folder, src, cap in jobs:
        pqs = list(folder.glob("**/*.parquet"))
        if not pqs:
            continue
        names = _hf_class_names(pqs[0]) or {}

        def lab(rec, _names=names):
            raw = rec["label"] if "label" in rec else rec.get("disease") or rec.get("class")
            if isinstance(raw, (int, float)) or (isinstance(raw, str) and str(raw).isdigit()):
                name_ = _names.get(int(raw), str(raw))
            else:
                name_ = str(raw)
            name_ = name_.replace(" ", "_").replace("Redrot", "Red_rot").replace("RedRot", "Red_rot")
            name_ = name_.replace("Normal_leaf", "healthy").replace("Healthy_Leaves", "healthy")
            if name_ in {"Healthy", "healthy", "Normal"}:
                name_ = "healthy"
            if name_ in {"Yellow", "Yellow_Disease"}:
                name_ = "Yellow_leaf"
            if name_ in {"White_leaf", "White_Leaf"}:
                name_ = "White_leaf"
            if "___" in name_:
                return name_
            return slug_label("Sugarcane", name_)

        dest = DATA / "sugarcane" / f"materialized_{src}"
        material, c = _materialize_parquets(pqs, dest, lab, src, max_per_class=cap)
        for item in material:
            p, label = item[0], item[1]
            add(rows, p, label, src, domain="field")
            n += 1
        print(f"{src}: {c}")
    if n == 0:
        print("SKIP Sugarcane")
    else:
        print(f"Sugarcane total: {n}")


def collect_wheat(rows):
    n = 0
    agridrone_labels = set()
    # Classified folders from AgriDrone (preferred when present; download may still be running)
    ad = DATA / "wheat" / "agridrone"
    if ad.exists():
        mapping = {
            "wheat_healthy": slug_label("Wheat", "healthy"),
            "healthy": slug_label("Wheat", "healthy"),
            "wheat_leaf_rust": slug_label("Wheat", "Brown_rust"),
            "leaf_rust": slug_label("Wheat", "Brown_rust"),
            "brown_rust": slug_label("Wheat", "Brown_rust"),
            "wheat_yellow_rust": slug_label("Wheat", "Yellow_rust"),
            "yellow_rust": slug_label("Wheat", "Yellow_rust"),
            "stripe_rust": slug_label("Wheat", "Yellow_rust"),
            "wheat_stem_rust": slug_label("Wheat", "Stem_rust"),
            "stem_rust": slug_label("Wheat", "Stem_rust"),
            "wheat_smut": slug_label("Wheat", "Smut"),
            "wheat_blast": slug_label("Wheat", "Blast"),
            "wheat_aphid": slug_label("Wheat", "Aphid_damage"),
            "septoria": slug_label("Wheat", "Septoria"),
            "leaf_blight": slug_label("Wheat", "Leaf_blight"),
            "powdery_mildew": slug_label("Wheat", "Powdery_mildew"),
            "tan_spot": slug_label("Wheat", "Tan_spot"),
            "fusarium_head_blight": slug_label("Wheat", "Fusarium_head_blight"),
            "scab": slug_label("Wheat", "Fusarium_head_blight"),
            "glume_blotch": slug_label("Wheat", "Glume_blotch"),
        }
        for folder, label in mapping.items():
            hits = [ad / folder] if (ad / folder).exists() else list(ad.glob(f"**/{folder}"))
            for d in hits:
                if not d.is_dir() or ".cache" in str(d):
                    continue
                c = 0
                for img in iter_images(d):
                    add(rows, img, label, "Wheat_AgriDrone", domain="field")
                    n += 1
                    c += 1
                if c:
                    agridrone_labels.add(label)
                    print(f"  AgriDrone {folder}: {c}")

    # AgML / GDFC-YOLO wheat disease detection (Qian et al. 2025; Ma 2024 Zenodo)
    # Category IDs verified against paper Table 1 instance counts:
    # 0 Powdery mildew 1020, 1 Scab/FHB 1295, 2 Leaf rust 1036, 3 Stripe rust 593,
    # 4 Glume blotch 428, 5 healthy wheat ear 624, 6 healthy wheat leaf 849.
    WHEAT_AGML = {
        0: "Powdery_mildew",
        1: "Fusarium_head_blight",
        2: "Brown_rust",
        3: "Yellow_rust",
        4: "Glume_blotch",
        5: "healthy",
        6: "healthy",
    }
    det = DATA / "wheat" / "agml_detection"
    pqs = [p for p in det.glob("**/*.parquet") if ".cache" not in str(p)]
    # Always supplement with the AgML field detection set when present.
    # AgriDrone folders may still be mid-download and often lack yellow (stripe) rust.
    if pqs:
        def _as_list(val):
            if val is None:
                return []
            if isinstance(val, (list, tuple)):
                return list(val)
            try:
                import numpy as np
                if isinstance(val, np.ndarray):
                    return val.tolist()
            except Exception:
                pass
            try:
                return list(val)
            except Exception:
                return []

        def lab(rec):
            objs = rec["objects"] if "objects" in rec else None
            cats = []
            if isinstance(objs, dict):
                cats = _as_list(objs.get("categories"))
                if not cats:
                    cats = _as_list(objs.get("category"))
            if not cats:
                return None
            disease = [int(c) for c in cats if int(c) not in (5, 6)]
            use = disease if disease else [int(c) for c in cats]
            winner = Counter(use).most_common(1)[0][0]
            return slug_label("Wheat", WHEAT_AGML.get(int(winner), f"class_{winner}"))

        def split_fn(rec):
            s = str(rec["split"] if "split" in rec else rec.get("split") or "").lower()
            if s in {"test", "val", "valid", "validation", "train"}:
                return "val" if s in {"val", "valid", "validation"} else s
            return ""

        material, c = _materialize_parquets(
            pqs, DATA / "wheat" / "materialized_agml", lab, "WheatAGML",
            max_per_class=900, split_fn=split_fn)
        for item in material:
            p, label = item[0], item[1]
            hint = item[2] if len(item) > 2 else ""
            add(rows, p, label, "Wheat_AgML_Detection", split_hint=hint, domain="field")
            n += 1
        print(f"Wheat AgML detection materialized: {c}")
    if n == 0:
        print("SKIP Wheat")
    else:
        print(f"Wheat total: {n}")


def collect_millet(rows):
    root = DATA / "millet"
    if not root.exists():
        print("SKIP Millet (no folder)")
        return
    mapping_keys = {
        "healthy": slug_label("PearlMillet", "healthy"),
        "sclerospora": slug_label("PearlMillet", "Downy_mildew"),
        "graminicola": slug_label("PearlMillet", "Downy_mildew"),
        "exserohilum": slug_label("PearlMillet", "Leaf_blight_Exserohilum"),
        "drecro": slug_label("PearlMillet", "Leaf_blight_Exserohilum"),
        "moesbu": slug_label("PearlMillet", "Smut"),
        "smut": slug_label("PearlMillet", "Smut"),
        "pyricularia": slug_label("PearlMillet", "Blast_Pyricularia"),
        "pyrisp": slug_label("PearlMillet", "Blast_Pyricularia"),
    }
    n = 0
    # extracted zips or raw zips later extracted into millet/extracted
    search_roots = [root / "extracted", root]
    for sr in search_roots:
        if not sr.exists():
            continue
        for d in sr.rglob("*"):
            if not d.is_dir():
                continue
            key = d.name.lower()
            label = None
            for k, lab in mapping_keys.items():
                if k in key:
                    label = lab
                    break
            if not label:
                continue
            # only count leaf-level dirs that actually contain images
            imgs = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT]
            if not imgs:
                continue
            for img in imgs:
                add(rows, img, label, "PearlMillet_Zenodo_EWA-BELT", domain="field")
                n += 1
    if n == 0:
        print("SKIP Millet (zips not extracted or 403/unavailable)")
    else:
        print(f"Pearl millet: {n}")


def load_ip102_classes():
    p = REPO / "vision" / "ip102_classes.txt"
    names = {}
    if not p.exists():
        return names
    for line in p.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"(\d+)\s+(.*)$", line)
        if not m:
            continue
        idx = int(m.group(1)) - 1  # file is 1-indexed
        name = re.sub(r"\s+", "_", m.group(2).strip())
        names[idx] = name
    return names


def collect_ip102(rows):
    names = load_ip102_classes()
    tar_path = None
    for cand in (DATA / "ip102").rglob("ip102_v1.1.tar"):
        tar_path = cand
        break
    # sometimes already extracted
    extracted = DATA / "ip102" / "extracted"
    n = 0
    if extracted.exists() and any(extracted.iterdir()):
        root = extracted
    elif tar_path and tar_path.exists() and tar_path.stat().st_size > 1_000_000_000:
        extracted.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {tar_path} ...")
        with tarfile.open(tar_path, "r") as t:
            t.extractall(extracted)
        root = extracted
    else:
        print("SKIP IP102 (archive not ready)")
        return
    # Detect layout: class folders or train.txt + images
    class_dirs = [d for d in root.rglob("*") if d.is_dir() and any(iter_images(d))]
    # If many numeric folders 0-101
    numeric = [d for d in class_dirs if d.name.isdigit()]
    if numeric:
        for d in numeric:
            idx = int(d.name)
            pname = names.get(idx, f"class_{idx}")
            label = f"Pest___{pname}"
            for img in iter_images(d):
                add(rows, img, label, "IP102", domain="field")
                n += 1
        print(f"IP102 (numeric folders): {n}")
        return
    # train/val/test text lists
    list_files = list(root.rglob("*.txt"))
    img_index = {p.name: p for p in iter_images(root)}
    used_lists = False
    for lf in list_files:
        if lf.name.lower() in {"classes.txt", "readme.txt"}:
            continue
        hint = "train"
        low = lf.name.lower()
        if "val" in low:
            hint = "val"
        elif "test" in low:
            hint = "test"
        for line in lf.read_text(errors="replace").splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            fn, lab = parts[0], parts[1]
            try:
                idx = int(lab)
            except ValueError:
                continue
            p = img_index.get(Path(fn).name)
            if p is None:
                # try relative
                hits = list(root.rglob(Path(fn).name))
                p = hits[0] if hits else None
            if p is None:
                continue
            pname = names.get(idx, f"class_{idx}")
            add(rows, p, f"Pest___{pname}", "IP102", split_hint=hint, domain="field")
            n += 1
            used_lists = True
    if used_lists:
        print(f"IP102 (list files): {n}")
        return
    # fallback: folder names
    for d in class_dirs:
        if d == root:
            continue
        pname = re.sub(r"\s+", "_", d.name)
        if pname.isdigit():
            pname = names.get(int(pname), pname)
        for img in iter_images(d):
            add(rows, img, f"Pest___{pname}", "IP102", domain="field")
            n += 1
    print(f"IP102: {n}")


def stratified_split(items, val_frac=0.1, test_frac=0.15):
    by = defaultdict(list)
    for r in items:
        by[r["label"]].append(r)
    train, val, test = [], [], []
    for lab, lst in by.items():
        RNG.shuffle(lst)
        n = len(lst)
        n_test = max(1, int(round(n * test_frac))) if n >= 8 else (1 if n >= 5 else 0)
        n_val = max(1, int(round(n * val_frac))) if n - n_test >= 8 else (1 if n - n_test >= 5 else 0)
        test.extend(lst[:n_test])
        val.extend(lst[n_test:n_test + n_val])
        train.extend(lst[n_test + n_val:])
    return train, val, test


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["path", "label", "source", "split_hint", "domain", "group"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    collect_plantvillage(rows)
    collect_plantdoc(rows)
    collect_rice(rows)
    collect_sugarcane(rows)
    collect_wheat(rows)
    collect_millet(rows)
    collect_ip102(rows)
    print("TOTAL raw rows", len(rows), "labels", len({r['label'] for r in rows}))

    # Split rules:
    # - PlantDoc official test -> field generalization test (never train)
    # - IP102 official test/val hints honored when present
    # - otherwise stratified 75/10/15, but plantvillage test tracked separately
    field_test = [r for r in rows if r["source"] == "PlantDoc" and r["split_hint"] == "test"]
    ip_test = [r for r in rows if r["source"] == "IP102" and r["split_hint"] == "test"]
    ip_val = [r for r in rows if r["source"] == "IP102" and r["split_hint"] == "val"]

    held = {id(r) for r in field_test + ip_test + ip_val}
    rest = [r for r in rows if id(r) not in held]

    train, val, test = stratified_split(rest, 0.10, 0.12)
    val = val + ip_val

    # Domain test slices
    pv_test = [r for r in test if r["source"] == "PlantVillage"]
    pest_test = ip_test + [r for r in test if r["group"] == "Pests" and r not in ip_test]
    # Priority crop tests (from stratified test + any leftover)
    def by_group(rs, g):
        return [r for r in rs if r["group"] == g]

    write_csv(OUT / "train.csv", train)
    write_csv(OUT / "val.csv", val)
    write_csv(OUT / "test.csv", test)
    write_csv(OUT / "test_plantvillage.csv", pv_test)
    write_csv(OUT / "test_field_plantdoc.csv", field_test)
    write_csv(OUT / "test_pest.csv", pest_test)
    for g in ["Wheat", "Rice", "Sugarcane", "Corn", "Millets", "Fruits_Vegetables_Others", "Pests"]:
        write_csv(OUT / f"test_{g}.csv", by_group(test + field_test + ip_test, g))

    # Stats
    def counts(rs):
        c = Counter((r["label"], r["source"], r["group"]) for r in rs)
        return c

    labels = sorted({r["label"] for r in rows})
    summary = {
        "n_labels": len(labels),
        "labels": labels,
        "totals": {
            "all": len(rows),
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "test_plantvillage": len(pv_test),
            "test_field_plantdoc": len(field_test),
            "test_pest": len(pest_test),
        },
        "by_source": dict(Counter(r["source"] for r in rows)),
        "by_group_all": dict(Counter(r["group"] for r in rows)),
        "by_group_train": dict(Counter(r["group"] for r in train)),
        "by_label_train": dict(Counter(r["label"] for r in train)),
        "by_label_all": dict(Counter(r["label"] for r in rows)),
        "sources_notes": {
            "PlantVillage": "Mendeley tywbtsjrjv unaugmented, 38 disease/healthy classes (Background dropped).",
            "PlantDoc": "pratikkayal/PlantDoc-Dataset official test used as field generalization set.",
            "Rice_Sethy_India": "Project-AgML/rice_leaf_disease_classification_india (Sethy et al., Mendeley fwcj7stb8r) — India, 4 diseases.",
            "Rice_BacterialFungal_Raw": "Project-AgML/rice_leaf_bacterial_fungal raw split (incl. healthy and additional field diseases).",
            "Sugarcane": "Mendeley 9424skmnrk (Daphal & Koli, Maharashtra, India) via HF InriaXagriscienceFM/sugarcane_disease_mendeley_classification.",
            "Wheat": "AgriDrone classified folders and/or Project-AgML wheat_disease_detection if folders were thin.",
            "PearlMillet": "Zenodo 10.5281/zenodo.17086194 (EWA-BELT / Burkina Faso) if download succeeded; otherwise documented as unavailable.",
            "IP102": "Official v1.1 from authors' Google Drive folder, academic use.",
        },
    }
    (OUT / "dataset_summary_raw.json").write_text(json.dumps(summary, indent=2))
    # also copy a pointer into the repo results later
    print(json.dumps(summary["totals"], indent=2))
    print("groups", summary["by_group_all"])
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
