"""Measure how accurate the eKYC pipeline is (numbers + charts for the slides).

Run:
  python evaluate.py                          # final unseen test set (data/final_eval), Tesseract
  python evaluate.py --data data --engine claude

Metrics (section 10 of the report):
  * OCR field accuracy       – share of fields read exactly right, per field
  * Character accuracy       – 1 - character error rate (less strict than exact match)
  * MRZ exact-read rate
  * Decision accuracy        – system decision == expected decision
  * FAR                      – fraudulent/invalid cards that were APPROVED
  * FRR                      – genuine cards that were NOT approved
  * Fraud detection rate     – fraudulent/invalid cards that were REJECTED
  * Processing time          – seconds per document
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kyc.mrz import to_mrz_text  # noqa: E402
from kyc.ocr import FIELDS  # noqa: E402
from kyc.pipeline import run  # noqa: E402

GENUINE = {"valid", "expiring_soon"}
INVALID = {"expired", "underage", "tampered_birth_date", "bad_mrz_checksum", "bad_fin_format"}
DECISIONS = ["APPROVED", "REVIEW", "REJECTED"]


NAME_FIELDS = ["surname", "given_name", "father_name"]


def char_accuracy(pred: str | None, true: str | None) -> float:
    if not true:
        return 1.0 if not pred else 0.0
    return SequenceMatcher(None, str(pred or ""), str(true)).ratio()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/final_eval"))
    ap.add_argument("--engine", default="tesseract", choices=["tesseract", "claude"])
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--no-name-fix", action="store_true", help="switch off the MRZ name correction (for comparison)")
    args = ap.parse_args()
    if args.no_name_fix:
        from kyc import ocr
        ocr.NAME_CORRECTION = False
    out = args.out / args.engine
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    truths = sorted((args.data / "ground_truth").glob("*.json"))
    if not truths:
        raise SystemExit(f"No ground truth in {args.data}. Run: python data/generate_ids.py --seed 2026 --scale 2 --out {args.data}")
    for i, tf in enumerate(truths, 1):
        gt = json.loads(tf.read_text())
        img = (args.data / "samples" / f"{gt['id']}.png").read_bytes()
        rep = run(img, args.engine)
        ex = rep["extracted"]
        row = {"id": gt["id"], "scenario": gt["scenario"], "expected": gt["expected_decision"],
               "decision": rep["decision"], "risk_score": rep["risk_score"],
               "seconds": rep["timings"]["total"], "mrz_exact": ex.get("mrz") == gt["fields"]["mrz"]}
        for f in FIELDS:
            row[f"ok_{f}"] = (str(ex.get(f) or "").upper() == str(gt["fields"][f]).upper())
            row[f"char_{f}"] = char_accuracy(str(ex.get(f) or "").upper(), str(gt["fields"][f]).upper())
        for f in NAME_FIELDS:  # letters right, ignoring ə→a, ş→s ... (the English OCR model can't read those)
            row[f"latin_{f}"] = to_mrz_text(str(ex.get(f) or "")) == to_mrz_text(str(gt["fields"][f]))
        rows.append(row)
        mark = "✓" if row["decision"] == row["expected"] else "✗"
        print(f"[{i:>3}/{len(truths)}] {mark} {gt['id']:<34} expected {row['expected']:<8} got {row['decision']:<8} ({row['seconds']:.2f}s)")

    n = len(rows)
    sharp = [r for r in rows if r["scenario"] not in ("blurry", "dark")]
    field_acc = {f: sum(r[f"ok_{f}"] for r in sharp) / len(sharp) for f in FIELDS}
    char_acc = {f: statistics.mean(r[f"char_{f}"] for r in sharp) for f in FIELDS}
    latin_acc = {f: sum(r[f"latin_{f}"] for r in sharp) / len(sharp) for f in NAME_FIELDS}
    genuine = [r for r in rows if r["scenario"] in GENUINE]
    invalid = [r for r in rows if r["scenario"] in INVALID]
    confusion = Counter((r["expected"], r["decision"]) for r in rows)

    metrics = {
        "engine": args.engine,
        "dataset": str(args.data),
        "documents": n,
        "decision_accuracy": sum(r["decision"] == r["expected"] for r in rows) / n,
        "FAR_invalid_approved": sum(r["decision"] == "APPROVED" for r in invalid) / max(len(invalid), 1),
        "FRR_genuine_not_approved": sum(r["decision"] != "APPROVED" for r in genuine) / max(len(genuine), 1),
        "fraud_detection_rate": sum(r["decision"] == "REJECTED" for r in invalid) / max(len(invalid), 1),
        "mrz_exact_read_rate_clear_photos": sum(r["mrz_exact"] for r in sharp) / len(sharp),
        "field_exact_accuracy_clear_photos": field_acc,
        "field_char_accuracy_clear_photos": char_acc,
        "name_letters_accuracy_clear_photos": latin_acc,
        "name_correction": not args.no_name_fix,
        "avg_seconds_per_document": statistics.mean(r["seconds"] for r in rows),
        "per_scenario_accuracy": {
            s: sum(r["decision"] == r["expected"] for r in rows if r["scenario"] == s)
               / sum(r["scenario"] == s for r in rows)
            for s in sorted({r["scenario"] for r in rows})},
        "confusion_matrix": {f"{e}->{d}": c for (e, d), c in sorted(confusion.items())},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    import csv
    with (out / "per_document.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- charts
    labels_az = {"surname": "Soyad", "given_name": "Ad", "father_name": "Ata adı", "birth_date": "Doğum t.",
                 "sex": "Cins", "document_number": "Sənəd №", "fin": "FİN", "issue_date": "Verilmə t.",
                 "expiry_date": "Bitmə t."}
    fig, ax = plt.subplots(figsize=(9, 4.5))
    xs = range(len(FIELDS))
    ax.bar([x - 0.2 for x in xs], [field_acc[f] * 100 for f in FIELDS], 0.4, label="Tam uyğunluq", color="#1e406e")
    ax.bar([x + 0.2 for x in xs], [char_acc[f] * 100 for f in FIELDS], 0.4, label="Simvol dəqiqliyi", color="#7aa6d6")
    ax.set_xticks(list(xs), [labels_az[f] for f in FIELDS], rotation=30, ha="right")
    ax.set_ylabel("%")
    ax.set_ylim(0, 105)
    ax.set_title(f"OCR dəqiqliyi sahələr üzrə ({args.engine}, aydın şəkillər)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "ocr_field_accuracy.png", dpi=160)

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    mat = [[confusion.get((e, d), 0) for d in DECISIONS] for e in DECISIONS]
    ax.imshow(mat, cmap="Blues")
    az = ["Təsdiq", "Əlavə yoxlama", "Rədd"]
    ax.set_xticks(range(3), az)
    ax.set_yticks(range(3), az)
    ax.set_xlabel("Sistemin qərarı")
    ax.set_ylabel("Gözlənilən qərar")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, mat[i][j], ha="center", va="center",
                    color="white" if mat[i][j] > max(map(max, mat)) / 2 else "black", fontsize=14)
    ax.set_title(f"Qərar matrisi (dəqiqlik {metrics['decision_accuracy']:.0%})")
    fig.tight_layout()
    fig.savefig(out / "decision_confusion.png", dpi=160)

    print("\n=== Nəticələr ===")
    print(f"Sənəd sayı:                 {n}")
    print(f"Qərar dəqiqliyi:            {metrics['decision_accuracy']:.1%}")
    print(f"Saxtakarlığın aşkarlanması: {metrics['fraud_detection_rate']:.1%}")
    print(f"FAR (saxta → təsdiq):       {metrics['FAR_invalid_approved']:.1%}")
    print(f"FRR (həqiqi → təsdiq yox):  {metrics['FRR_genuine_not_approved']:.1%}")
    print(f"MRZ tam oxunma:             {metrics['mrz_exact_read_rate_clear_photos']:.1%}")
    print(f"Orta emal vaxtı:            {metrics['avg_seconds_per_document']:.2f} san")
    print("Sahə dəqiqliyi:             " + ", ".join(f"{labels_az[f]} {v:.0%}" for f, v in field_acc.items()))
    print(f"\nFayllar: {out}/metrics.json, per_document.csv, ocr_field_accuracy.png, decision_confusion.png")


if __name__ == "__main__":
    main()
