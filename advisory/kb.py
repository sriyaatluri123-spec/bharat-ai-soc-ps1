#!/usr/bin/env python3
"""Grounded 4-language advisory lookup (English, Hindi, Telugu, Punjabi).

The KB is curated, not free-form LLM output. Unknown labels fall back to
crop-level India-region guidance and a KVK / extension escalation prompt.
Pesticide doses are deliberately not invented: farmers are directed to
CIBRC-approved products and the local KVK / SAU advisory.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KB_PATH = ROOT / "kb.json"
LANGS = ("en", "hi", "te", "pa")

_KB = None


def _load():
    global _KB
    if _KB is None:
        _KB = json.loads(KB_PATH.read_text(encoding="utf-8"))
    return _KB


def normalize_label(label: str) -> str:
    s = (label or "").strip()
    s = s.replace(" ", "_")
    # common synonym folding so PlantVillage / HF names share a card
    # Longer synonyms first so "Yellow" does not rewrite "Yellow_rust".
    repl = {
        "Bacterial_Leaf_Blight": "Bacterial_blight",
        "Bacterialblight": "Bacterial_blight",
        "Brown_Spot": "Brown_spot",
        "Brownspot": "Brown_spot",
        "Leaf_Blast": "Blast",
        "Stripe_rust": "Yellow_rust",
        "Leaf_rust": "Brown_rust",
        "RedRot": "Red_rot",
        "Redrot": "Red_rot",
        "Normal_leaf": "healthy",
    }
    for a, b in sorted(repl.items(), key=lambda kv: -len(kv[0])):
        s = s.replace(a, b)
    if "___" in s:
        crop, dis = s.split("___", 1)
        exact = {
            "Yellow": "Yellow_leaf",
            "Healthy": "healthy",
            "healthy": "healthy",
            "Scab": "Fusarium_head_blight",
            "scab": "Fusarium_head_blight",
        }
        s = f"{crop}___{exact.get(dis, dis)}"
    return s


def _aliases(label: str):
    lab = normalize_label(label)
    yield lab
    crop, _, disease = lab.partition("___")
    yield f"{crop}___{disease}"
    # fold punctuation variants
    yield re.sub(r"[,]", "", lab)
    yield lab.replace("__", "_")
    if disease.lower() == "healthy":
        yield f"{crop}___healthy"


def lookup(label: str, lang: str = "en", severity_tier: str = "Mild",
           escalate: bool = False, crop: str | None = None,
           disease: str | None = None) -> dict:
    kb = _load()
    lang = lang if lang in LANGS else "en"
    lab = normalize_label(label or "")
    card = None
    matched = None
    for a in _aliases(lab):
        if a in kb["entries"]:
            card = kb["entries"][a]
            matched = a
            break
    if card is None:
        crop_name = crop or lab.split("___", 1)[0]
        # pest crop-level
        if lab.startswith("Pest___") or (crop_name == "Pest"):
            card = kb["fallbacks"].get("Pests")
            matched = "Pests"
        else:
            card = kb["fallbacks"].get(crop_name) or kb["fallbacks"]["generic"]
            matched = crop_name if crop_name in kb["fallbacks"] else "generic"

    # language pack with English fallback
    pack = card.get(lang) or card.get("en") or {}
    en = card.get("en") or {}

    def g(key, default=""):
        return pack.get(key) or en.get(key) or default

    severity_note = (kb.get("severity_notes", {}).get(lang, {}) or {}).get(severity_tier, "")
    escalate_msg = ""
    if escalate:
        escalate_msg = (kb.get("escalate_kvk", {}).get(lang)
                        or kb.get("escalate_kvk", {}).get("en") or "")

    text = "\n\n".join(x for x in [
        g("name"),
        g("what"),
        g("action"),
        g("prevention"),
        (g("regions") and (("Region focus: " if lang == "en" else "") + g("regions"))),
        severity_note,
        escalate_msg,
    ] if x)

    return {
        "lang": lang,
        "label": lab,
        "matched_key": matched,
        "source": "grounded_kb",
        "name": g("name"),
        "what": g("what"),
        "action": g("action"),
        "prevention": g("prevention"),
        "regions": g("regions"),
        "severity_note": severity_note,
        "escalate_message": escalate_msg,
        "text": text.strip(),
        "disclaimer": kb.get("disclaimer", {}).get(lang) or kb.get("disclaimer", {}).get("en", ""),
    }
