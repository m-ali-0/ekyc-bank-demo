"""Evaluate receipt reading (image -> JSON) on the open datasets.

    python evaluate_receipts.py --n 100 --engine tesseract

Per field:
  total     – exact match of the digits (e.g. "60.000" == "60,000")
  date      – exact ISO date (SROIE only; CORD has no date label)
  merchant  – similarity >= 80% after removing spaces/punctuation (SROIE only)
  address   – similarity >= 80% (SROIE only)
Outputs: results/receipts_<engine>/metrics.json, per_receipt.csv, field_accuracy.png
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data.receipt_data import CREDIT, iter_receipts  # noqa: E402
from kyc.receipt import digits, merchant_key, normalise_truth_date, run  # noqa: E402


def similar(a, b) -> bool:
    a, b = merchant_key(a), merchant_key(b)
    return bool(a and b) and SequenceMatcher(None, a, b).ratio() >= 0.8


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="receipts per dataset")
    ap.add_argument("--engine", default="tesseract", choices=["tesseract", "claude"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out) / f"receipts_{args.engine}"
    out.mkdir(parents=True, exist_ok=True)

    rows, metrics = [], {}
    for source in ["sroie", "cord"]:
        fields = ["total", "date", "merchant", "address"] if source == "sroie" else ["total"]
        hits = {f: 0 for f in fields}
        decisions = {"READ": 0, "REVIEW": 0, "UNREADABLE": 0}
        n, secs = 0, 0.0
        for r in iter_receipts(source, args.n):
            res = run(r["image_bytes"], args.engine)
            e, gt = res["extracted"], r["truth"]
            ok = {"total": bool(digits(gt["total"])) and digits(e.get("total")) == digits(gt["total"])}
            if source == "sroie":
                ok["date"] = e.get("date") == normalise_truth_date(gt["date"])
                ok["merchant"] = similar(e.get("merchant"), gt["merchant"])
                ok["address"] = similar(e.get("address"), gt["address"])
            for f in fields:
                hits[f] += ok[f]
            decisions[res["decision"]] += 1
            n += 1
            secs += res["seconds"]
            rows.append({"id": r["id"], "source": source, "decision": res["decision"],
                         "total_pred": e.get("total"), "total_true": gt["total"],
                         "date_pred": e.get("date"), "date_true": gt.get("date"),
                         **{f"{f}_ok": int(ok[f]) for f in fields}, "seconds": res["seconds"]})
            print(f"[{source} {n:3d}/{args.n}] {r['id']:<22} total {'✓' if ok['total'] else '✗'}", flush=True)
        metrics[source] = {
            "dataset": CREDIT[source], "receipts": n,
            "field_accuracy": {f: round(hits[f] / n, 3) for f in fields},
            "decisions": decisions, "avg_seconds": round(secs / n, 2),
        }

    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out / "per_receipt.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    labels = {"total": "Yekun məbləğ", "date": "Tarix", "merchant": "Satıcı", "address": "Ünvan"}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = list(labels)
    x = range(len(names))
    for i, (source, color) in enumerate([("sroie", "#2a6f97"), ("cord", "#e07a5f")]):
        acc = metrics[source]["field_accuracy"]
        vals = [acc.get(f) for f in names]
        xs = [j + (i - 0.5) * 0.38 for j in x]
        bars = ax.bar([a for a, v in zip(xs, vals) if v is not None], [v * 100 for v in vals if v is not None],
                      width=0.36, color=color, label=f"{source.upper()} (n={metrics[source]['receipts']})")
        ax.bar_label(bars, fmt="%.0f%%", fontsize=9)
    ax.set_xticks(list(x), [labels[f] for f in names])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Düzgün oxunma, %")
    ax.set_title(f"Qəbz oxuma dəqiqliyi ({args.engine})")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "field_accuracy.png", dpi=150)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
