#!/usr/bin/env python3
"""End-to-end smoke test: PlantDoc field image + pest image + KB languages."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path("/workspace/bharat_arm_ps1/data/unified")
sys.path.insert(0, str(REPO))


def first_row(csv_path, pred=None):
    if not csv_path.exists():
        return None
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            if pred is None or pred(r):
                if Path(r["path"]).exists():
                    return r
    return None


def main():
    from vision.pipeline import run_vision, VisionEngine
    from advisory.runner import advise

    # Prefer the already-loaded engine via run_vision (creates one per call —
    # acceptable for a short smoke test).
    field = first_row(DATA / "test_field_plantdoc.csv")
    pest = first_row(DATA / "test_pest.csv", lambda r: "rice" in r["label"].lower() or r["label"].startswith("Pest___"))
    wheat = first_row(DATA / "test_Wheat.csv")
    rice = first_row(DATA / "test_Rice.csv")
    cases = [("plantdoc_field", field), ("pest", pest), ("wheat", wheat), ("rice", rice)]
    report = {"ok": True, "cases": []}
    for name, row in cases:
        if not row:
            report["cases"].append({"name": name, "skipped": True})
            continue
        out_overlay = REPO / "results" / "smoke" / f"{name}_overlay.jpg"
        out_overlay.parent.mkdir(parents=True, exist_ok=True)
        vis = run_vision(row["path"], overlay_path=str(out_overlay))
        cards = {lang: advise(vis["prediction"]["label"], lang=lang,
                              severity_tier=vis["severity"]["severity_tier"],
                              escalate=vis["gate"]["escalate"]) for lang in ("en", "hi", "te", "pa")}
        item = {
            "name": name,
            "path": row["path"],
            "true_label": row["label"],
            "pred": vis["prediction"]["label"],
            "confidence": vis["prediction"]["confidence"],
            "backend": vis["prediction"]["backend"],
            "latency_ms": vis["prediction"]["latency_ms"],
            "severity": vis["severity"],
            "escalate": vis["gate"]["escalate"],
            "advisory_langs": {k: v["text"][:180] for k, v in cards.items()},
            "match": vis["prediction"]["label"] == row["label"],
        }
        report["cases"].append(item)
        print(f"{name}: true={row['label']} pred={item['pred']} conf={item['confidence']:.3f} "
              f"sev={item['severity']['severity_tier']} lang_ok={all(cards[l]['text'] for l in cards)}")
    (REPO / "results" / "smoke_test.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("wrote results/smoke_test.json")
    if not any(c.get("pred") for c in report["cases"]):
        sys.exit("smoke test found no runnable cases")


if __name__ == "__main__":
    main()
