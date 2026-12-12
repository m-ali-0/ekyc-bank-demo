"""Full eKYC pipeline: image bytes in -> structured report out."""
from __future__ import annotations

import time

from . import ocr, preprocess, rules

DECISION_AZ = {"APPROVED": "Təsdiqləndi", "REVIEW": "Əlavə yoxlama", "REJECTED": "Rədd edildi"}


def run(image_bytes: bytes, engine: str = "tesseract") -> dict:
    timings = {}
    t0 = time.perf_counter()

    img = preprocess.decode(image_bytes)
    quality = preprocess.quality(img)
    card, found = preprocess.detect_document(img)
    timings["preprocess"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    extracted = ocr.extract(card, engine)
    timings["ocr"] = time.perf_counter() - t1

    t2 = time.perf_counter()
    checks = rules.run_checks(extracted, quality)
    result = rules.decide(checks)
    timings["rules"] = time.perf_counter() - t2
    timings["total"] = time.perf_counter() - t0

    return {
        "engine": engine,
        "quality": quality,
        "document_found": found,
        "card_image": card,
        "extracted": extracted,
        **result,
        "decision_az": DECISION_AZ[result["decision"]],
        "timings": {k: round(v, 3) for k, v in timings.items()},
    }
