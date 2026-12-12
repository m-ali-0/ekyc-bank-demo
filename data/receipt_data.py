"""Open receipt datasets used to test receipt reading.

  * SROIE 2019 (ICDAR), test split – 361 scanned store receipts, CC BY 4.0
    https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE
    labels: company, date, address, total
  * CORD v2 (NAVER Clova), test split – 100 phone photos of receipts, CC BY 4.0
    https://huggingface.co/datasets/naver-clova-ix/cord-v2
    labels: line items, subtotal, tax, total

Run:  python data/receipt_data.py [N]   (exports N sample images of each for the app, default 20;
                                         CORD photos are saved as JPEG to keep the repository small)
"""
from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent / "receipts"
SOURCES = {
    "sroie": ROOT / "sroie" / "test.parquet",
    "cord": ROOT / "cord" / "test.parquet",
}
CREDIT = {
    "sroie": "ICDAR 2019 SROIE (CC BY 4.0)",
    "cord": "CORD v2, NAVER Clova (CC BY 4.0)",
}


def _norm_sroie(row: dict) -> dict:
    e = row["entities"] or {}
    return {"merchant": e.get("company"), "date": e.get("date"), "address": e.get("address"),
            "total": e.get("total"), "items": None}


def _norm_cord(row: dict) -> dict:
    gt = json.loads(row["ground_truth"])["gt_parse"]
    menu = gt.get("menu") or []
    if isinstance(menu, dict):
        menu = [menu]
    items = [{"name": m.get("nm"), "qty": m.get("cnt"), "price": m.get("price")} for m in menu]
    total = (gt.get("total") or {}).get("total_price")
    if isinstance(total, list):
        total = total[-1]
    return {"merchant": None, "date": None, "address": None, "total": total, "items": items}


def iter_receipts(source: str, limit: int | None = None) -> Iterator[dict]:
    """Yield {id, source, image_bytes, truth} without writing images to disk."""
    path = SOURCES[source]
    if not path.exists():
        raise SystemExit(f"{path} is missing. Download the test split first (see the README).")
    table = pq.read_table(path)
    n = table.num_rows if limit is None else min(limit, table.num_rows)
    for i in range(n):
        row = table.slice(i, 1).to_pylist()[0]
        truth = _norm_sroie(row) if source == "sroie" else _norm_cord(row)
        rid = row.get("key") or f"{i:03d}"
        yield {"id": f"{source}_{rid}", "source": source, "image_bytes": row["image"]["bytes"], "truth": truth}


def main() -> None:
    per_source = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    for source in SOURCES:
        out_img = ROOT / source / "samples"
        out_gt = ROOT / source / "ground_truth"
        out_img.mkdir(parents=True, exist_ok=True)
        out_gt.mkdir(parents=True, exist_ok=True)
        for old in list(out_img.glob("*")) + list(out_gt.glob("*")):
            old.unlink()
        n = 0
        for r in iter_receipts(source, per_source):
            name = re.sub(r"[^A-Za-z0-9_]", "_", r["id"])
            if r["image_bytes"][:4] == b"\x89PNG":  # large phone-photo PNGs (CORD) -> JPEG
                img = Image.open(io.BytesIO(r["image_bytes"])).convert("RGB")
                img.thumbnail((1600, 1600))
                img.save(out_img / f"{name}.jpg", quality=88)
            else:
                (out_img / f"{name}.jpg").write_bytes(r["image_bytes"])
            (out_gt / f"{name}.json").write_text(json.dumps(r["truth"], ensure_ascii=False, indent=2))
            n += 1
        print(f"{source}: exported {n} receipts to {out_img}")


if __name__ == "__main__":
    main()
