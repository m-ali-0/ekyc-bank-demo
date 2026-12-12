"""Stage 3: read the document and return structured JSON.

Two engines with the same output format:
  * "claude"    – a vision LLM (Claude) reads the card and returns JSON directly
  * "tesseract" – classic OCR (offline, free) + label-anchored parsing

Output dict keys: surname, given_name, father_name, birth_date, sex,
document_number, fin, issue_date, expiry_date (dates ISO YYYY-MM-DD or None),
mrz (list of 3 strings or None), uncertain_fields (list), engine.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
from datetime import datetime

import cv2
import numpy as np
import pytesseract

from .preprocess import enhance_for_ocr

NAME_CORRECTION = True  # correct printed names with MRZ line 3 (switch off to measure the effect)

FIELDS = ["surname", "given_name", "father_name", "birth_date", "sex",
          "document_number", "fin", "issue_date", "expiry_date"]

CLAUDE_MODEL = "claude-opus-5-5"


# ---------------------------------------------------------------- helpers
def _iso(d: str | None) -> str | None:
    """'16.11.1986' -> '1986-11-16'"""
    if not d:
        return None
    for fmt in ("%d.%m.%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(d.strip(), fmt).date().isoformat()
        except ValueError:
            pass
    return None


def available_engines() -> list[str]:
    engines = []
    if _claude_credentials_present():
        engines.append("claude")
    if shutil.which("tesseract"):
        engines.append("tesseract")
    return engines


def _claude_credentials_present() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    # `ant auth login` stores a profile here; the SDK picks it up automatically
    return os.path.isdir(os.path.expanduser("~/.config/anthropic"))


def extract(card: np.ndarray, engine: str) -> dict:
    if engine == "claude":
        return extract_claude(card)
    return extract_tesseract(card)


# ---------------------------------------------------------------- Tesseract
# Template zones for the sample card layout, on the card normalised to 1000 px wide.
# Real eKYC systems first detect the document type, then read each field from
# that type's template (x0, y0, x1, y1, tesseract char whitelist).
_DIGITS_DOT = "0123456789."
_ZONES = {
    "surname":         (285, 105, 640, 145, None),
    "given_name":      (285, 165, 640, 205, None),
    "father_name":     (285, 225, 640, 265, None),
    "birth_date":      (285, 285, 640, 325, _DIGITS_DOT),
    "sex":             (285, 345, 640, 385, "KMQF/ "),
    "document_number": (645, 105, 1000, 145, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"),
    "fin":             (645, 165, 1000, 205, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"),
    "issue_date":      (645, 225, 1000, 265, _DIGITS_DOT),
    "expiry_date":     (645, 285, 1000, 325, _DIGITS_DOT),
}
_MRZ_WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"


def _read_zone(grey: np.ndarray, zone: tuple) -> tuple[str, float]:
    x0, y0, x1, y1, wl = zone
    crop = grey[y0:y1, x0:x1]
    crop = cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_REPLICATE)
    cfg = "--psm 7" + (f" -c tessedit_char_whitelist={wl}" if wl else "")
    data = pytesseract.image_to_data(crop, lang="eng", config=cfg, output_type=pytesseract.Output.DICT)
    words = [(t, float(c)) for t, c in zip(data["text"], data["conf"]) if t.strip() and float(c) >= 0]
    if not words:
        return "", 0.0
    return " ".join(t for t, _ in words).strip(), min(c for _, c in words)


def _mrz_variants(crop: np.ndarray):
    """Several versions of the same MRZ line; each one fixes different OCR mistakes."""
    yield crop
    yield cv2.GaussianBlur(crop, (3, 3), 0)
    yield cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(crop)
    yield cv2.resize(crop, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    yield cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def _read_mrz(grey: np.ndarray) -> tuple[list[str] | None, list[str]]:
    """Read each MRZ line several ways, then let the check digits choose.

    The first combination whose check digits all pass wins; if none passes,
    the most frequent reading is kept (and the checksum rule will flag it).
    """
    from collections import Counter
    from itertools import product

    from .mrz import clean_lines, correct_ocr, parse_td1
    h = grey.shape[0]
    per_line: list[list[str]] = []
    for i in range(3):
        y0 = h - 168 + i * 50
        crop = cv2.copyMakeBorder(grey[y0:y0 + 56, :], 10, 10, 10, 10, cv2.BORDER_REPLICATE)
        reads = []
        for v in _mrz_variants(crop):
            txt = pytesseract.image_to_string(
                v, lang="eng", config=f"--psm 7 -c tessedit_char_whitelist={_MRZ_WHITELIST}")
            txt = txt.strip().replace(" ", "")
            if len(txt) >= 25:
                reads.append((txt + "<" * 30)[:30])
        per_line.append([t for t, _ in Counter(reads).most_common()])
    if not all(per_line):
        return None, []

    fallback = None
    for l1, l2 in product(per_line[0], per_line[1]):
        cleaned = clean_lines([l1, l2, per_line[2][0]])
        if not cleaned:
            continue
        fixed, notes = correct_ocr(cleaned)
        fallback = fallback or (fixed, notes)
        if parse_td1(fixed)["valid"]:
            return fixed, notes
    return fallback if fallback else (None, [])


_DATE_RE = re.compile(r"(\d{2})[.,\s]+(\d{2})[.,\s]+(\d{4})")


def _parse_date(text: str) -> str | None:
    """'20.11.2033' or '20.11 2033' (OCR often loses a dot) -> '2033-11-20'"""
    m = _DATE_RE.search(text)
    return _iso(f"{m.group(1)}.{m.group(2)}.{m.group(3)}") if m else None


def extract_tesseract(card_bgr: np.ndarray) -> dict:
    grey = enhance_for_ocr(card_bgr)
    plain = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)
    if plain.mean() < 90:  # dark photo: use the contrast-enhanced image for the MRZ too
        plain = grey
    result: dict = {}
    uncertain: list[str] = []
    plain_grey = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)
    for field, zone in _ZONES.items():
        value, conf = _read_zone(grey, zone)
        if field.endswith("_date"):
            value = _parse_date(value)
            if not value:  # retry on the un-enhanced image
                raw, conf = _read_zone(plain_grey, zone)
                value = _parse_date(raw)
        elif field == "sex":
            v = value.upper()
            value = "M" if "M" in v or "K" in v else ("F" if "F" in v or "Q" in v else None)
        elif field in ("document_number", "fin"):
            value = value.replace(" ", "").upper() or None
        else:
            value = value or None
        result[field] = value
        if value and conf < 75:
            uncertain.append(field)
    result["mrz"], result["mrz_corrections"] = _read_mrz(plain)
    if result["mrz"]:
        from .mrz import repair_with_printed_fin
        result["mrz"], note = repair_with_printed_fin(result["mrz"], result.get("fin"))
        if note:
            result["mrz_corrections"].append(note)
        # names have no check digit: correct the printed reading letter by letter with MRZ line 3
        from .mrz import correct_name, parse_td1 as _parse
        parsed = _parse(result["mrz"])
        truncated = not result["mrz"][2].endswith("<")  # line 3 full: the name was cut off
        result["printed_names_raw"] = {"surname": result.get("surname"), "given_name": result.get("given_name")}
        for field, mrz_key in (("surname", "surname"), ("given_name", "given_names")) if NAME_CORRECTION else ():
            fixed, note = correct_name(result.get(field), parsed.get(mrz_key), truncated)
            if note:
                result[field] = fixed
                result["mrz_corrections"].append(note)
                if note.startswith("Ad oxunmadı"):
                    uncertain.append(field)  # letters are right, but ə/ş/ü are lost
                elif field in uncertain:
                    uncertain.remove(field)
    result["uncertain_fields"] = sorted(set(uncertain + [f for f in FIELDS if not result.get(f)]))
    result["engine"] = "tesseract"
    return result


# ---------------------------------------------------------------- Claude
_SCHEMA = {
    "type": "object",
    "properties": {
        "surname": {"type": ["string", "null"]},
        "given_name": {"type": ["string", "null"]},
        "father_name": {"type": ["string", "null"]},
        "birth_date": {"type": ["string", "null"], "description": "YYYY-MM-DD"},
        "sex": {"type": ["string", "null"], "description": "M or F"},
        "document_number": {"type": ["string", "null"]},
        "fin": {"type": ["string", "null"], "description": "FİN code exactly as printed"},
        "issue_date": {"type": ["string", "null"], "description": "YYYY-MM-DD"},
        "expiry_date": {"type": ["string", "null"], "description": "YYYY-MM-DD"},
        "mrz": {"type": ["array", "null"], "items": {"type": "string"},
                "description": "The machine readable zone lines, exactly as printed, '<' included"},
        "uncertain_fields": {"type": "array", "items": {"type": "string"},
                             "description": "Names of fields that were hard to read"},
    },
    "required": FIELDS + ["mrz", "uncertain_fields"],
    "additionalProperties": False,
}

_PROMPT = (
    "You are the OCR stage of a bank's ID verification system. Read the identity card in the "
    "image and transcribe each field exactly as printed (keep Azerbaijani letters such as Ə, Ş, "
    "İ). Convert printed dates DD.MM.YYYY to YYYY-MM-DD. Copy the MRZ lines character by "
    "character, without correcting them: the bank checks them separately, so a misprint must "
    "stay visible. Do not judge whether the document is genuine. Use null for anything you "
    "cannot read, and list fields you are unsure about in uncertain_fields."
)


def extract_claude(card_bgr: np.ndarray) -> dict:
    import anthropic

    ok, png = cv2.imencode(".png", card_bgr)
    if not ok:
        raise ValueError("Şəkil kodlaşdırıla bilmədi.")
    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=4000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if the model declines, the API retries on a fallback model
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": _SCHEMA}},
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.standard_b64encode(png.tobytes()).decode()}},
                {"type": "text", "text": _PROMPT},
            ],
        }],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Model sorğunu rədd etdi.")
    text = next(b.text for b in response.content if b.type == "text")
    result = json.loads(text)
    if result.get("mrz"):
        from .mrz import clean_lines
        result["mrz"] = clean_lines(result["mrz"])
    result["engine"] = "claude"
    return result
