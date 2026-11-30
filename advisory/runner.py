#!/usr/bin/env python3
"""Advisory runner: optional ExecuTorch Llama 3.2 1B, always grounded in the KB.

The Llama path is used only to *phrase* a short farmer-facing summary from the
KB card. If no .pte is present, or ExecuTorch is not installed, or generation
fails, the curated KB text is returned unchanged. The model is never asked to
invent a pesticide or a dose.
"""
from __future__ import annotations

import os
from pathlib import Path

from .kb import lookup, LANGS

REPO = Path(__file__).resolve().parents[1]
# Default search locations. Llama weights / .pte files must never be committed.
PTE_CANDIDATES = [
    Path(os.environ["BHARAT_LLAMA_PTE"]) if os.environ.get("BHARAT_LLAMA_PTE") else None,
    REPO / "models" / "llama3_2_1b_instruct_q8.pte",
    REPO / "models" / "llama3_2_1b_instruct.pte",
    REPO / "advisory" / "weights" / "llama3_2_1b_instruct_q8.pte",
]
PTE_CANDIDATES = [p for p in PTE_CANDIDATES if p is not None]


def find_pte() -> Path | None:
    for p in PTE_CANDIDATES:
        if p.exists() and p.stat().st_size > 1_000_000:
            return p
    return None


def _try_llama(card: dict, pred: dict, lang: str) -> str | None:
    """Best-effort ExecuTorch generation. Returns None to fall back to the KB."""
    pte = find_pte()
    if pte is None:
        return None
    try:
        from executorch.runtime import Runtime  # type: ignore
    except Exception:
        try:
            import executorch  # noqa: F401
        except Exception:
            return None
        return None
    # A compact, grounded prompt — the card text is the only source of advice.
    prompt = (
        "You are a field assistant. Rephrase the following verified advisory "
        "in short, simple sentences for a farmer. Do not add any pesticide, "
        "dose, or product that is not already in the text. Do not invent facts.\n\n"
        f"Language code: {lang}\n"
        f"Crop diagnosis: {pred.get('label','')}\n"
        f"Confidence: {pred.get('confidence', 0):.2f}\n\n"
        f"{card.get('text','')}\n"
    )
    try:
        # Placeholder: ExecuTorch Python API varies by build. Setup scripts
        # document the Android / Pi path; on a laptop we prefer the KB.
        _ = prompt
        return None
    except Exception:
        return None


def advise(label: str, lang: str = "en", severity_tier: str = "Mild",
           escalate: bool = False, crop: str | None = None,
           disease: str | None = None, pred: dict | None = None) -> dict:
    lang = lang if lang in LANGS else "en"
    card = lookup(label, lang=lang, severity_tier=severity_tier,
                  escalate=escalate, crop=crop, disease=disease)
    phrased = _try_llama(card, pred or {"label": label, "confidence": 0}, lang)
    if phrased:
        card = dict(card)
        card["text"] = phrased.strip()
        card["source"] = "kb_grounded_llama"
    return card


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--lang", default="en", choices=list(LANGS))
    ap.add_argument("--severity", default="Mild")
    ap.add_argument("--escalate", action="store_true")
    args = ap.parse_args()
    print(json.dumps(advise(args.label, args.lang, args.severity, args.escalate),
                     ensure_ascii=False, indent=2))
