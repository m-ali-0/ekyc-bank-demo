"""Receipt reading: image -> structured JSON (+ basic consistency checks).

Engines (same output format):
  * "tesseract" – OCR the whole receipt, then find fields with text rules
  * "claude"    – a vision LLM reads the receipt and returns JSON directly

Output: merchant, date (ISO), address, total (as printed), total_value (number),
currency, items [{name, qty, price}], receipt_number, uncertain_fields, raw_text, engine.
"""
from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime

import cv2
import numpy as np
import pytesseract

from .ocr import CLAUDE_MODEL

FIELDS = ["merchant", "date", "address", "total"]

# ---------------------------------------------------------------- helpers
_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
_DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})[/.\-](\d{1,2})[/.\-](\d{1,2})\b"), "ymd"),
    (re.compile(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})\b"), "dmy"),
    (re.compile(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2})\b"), "dmy2"),
    (re.compile(r"\b(\d{1,2})[\s\-]*(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*[\s\-,]*(\d{2,4})\b", re.I), "dMy"),
]
_AMOUNT = re.compile(r"(?<![\d])(\d{1,3}(?:[,. ]\d{3})+(?:[.,]\d{2})?|\d+[.,]\d{2}|\d{3,})(?![\d%])")
_TOTAL_WORDS = ["GRAND TOTAL", "TOTAL AMOUNT", "TOTAL RM", "TOTAL", "AMOUNT DUE", "NETT", "NET TOTAL",
                "ROUNDED", "JUMLAH", "CƏMİ", "CEMI", "YEKUN", "TOPLAM", "ÖDƏNİLƏCƏK", "MƏBLƏĞ"]
_NOT_TOTAL = ["SUBTOTAL", "SUB TOTAL", "SUB-TOTAL", "TOTAL QTY", "TOTAL ITEM", "TOTAL QUANTITY",
              "TOTAL DISCOUNT", "TOTAL GST", "TOTAL TAX", "TOTAL EXCL", "TOTAL SAVING"]
_COMPANY_HINT = re.compile(r"\b(SDN\.?\s*BHD|BHD|ENTERPRISE|TRADING|LTD|LLC|MMC|ASC|QSC|MARKET|RESTAURANT|"
                           r"RESTORAN|STORE|SHOP|MART|BAKERY|CAFE|HARDWARE|STATIONERY|BOOK)\b", re.I)
_SKIP_LINE = re.compile(r"(COPY|TAX INVOICE|RECEIPT|WELCOME|THANK|INVOICE|^\W*$)", re.I)
_ADDRESS_END = re.compile(r"(TEL|PHONE|FAX|GST|ROC|REG|INVOICE|DATE|CASHIER|E-?MAIL|WWW|HTTP)", re.I)


def parse_date(text: str) -> str | None:
    """First date found in text -> ISO YYYY-MM-DD (day-first, as in AZ and Malaysia)."""
    for rx, kind in _DATE_PATTERNS:
        for m in rx.finditer(text):
            try:
                if kind == "ymd":
                    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                elif kind == "dMy":
                    d, mo, y = int(m.group(1)), _MONTHS[m.group(2)[:3].upper()], int(m.group(3))
                else:
                    d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
                if y < 100:
                    y += 2000
                return date(y, mo, d).isoformat()
            except (ValueError, KeyError):
                continue
    return None


def amount_value(s: str | None) -> float | None:
    """'1,234.50' -> 1234.5 ; '60.000' (thousands) -> 60000 ; '11,000' -> 11000"""
    if not s:
        return None
    s = re.sub(r"[^\d.,]", "", str(s))
    if not s:
        return None
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):          # only thousands separators
        return float(re.sub(r"[.,]", "", s))
    m = re.fullmatch(r"([\d.,]*?)[.,](\d{1,2})", s)       # decimal part at the end
    if m:
        return float(re.sub(r"[.,]", "", m.group(1)) + "." + m.group(2))
    return float(re.sub(r"[.,]", "", s))


def digits(s) -> str:
    return re.sub(r"\D", "", str(s or ""))


# ---------------------------------------------------------------- Tesseract
def _prepare(img: np.ndarray, binarise: bool = False) -> np.ndarray:
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = grey.shape
    if w < 1400:  # receipts are narrow: upscale so small print is readable
        f = 1400 / w
        grey = cv2.resize(grey, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    if binarise:  # phone photos with shadows: local (adaptive) threshold
        grey = cv2.adaptiveThreshold(cv2.GaussianBlur(grey, (3, 3), 0), 255,
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
    return grey


def _find_total(lines: list[str]) -> str | None:
    for word in _TOTAL_WORDS:
        for i, ln in enumerate(lines):
            up = ln.upper()
            if word in up and not any(n in up for n in _NOT_TOTAL):
                found = _AMOUNT.findall(ln)
                if not found and i + 1 < len(lines):  # amount printed on the next line
                    found = _AMOUNT.findall(lines[i + 1])
                if found:
                    return found[-1].replace(" ", "")
    # fallback: largest amount with decimals on the receipt
    amounts = [a for ln in lines for a in _AMOUNT.findall(ln) if re.search(r"[.,]\d{2}$", a)]
    vals = [(amount_value(a) or 0, a) for a in amounts]
    return max(vals)[1] if vals else None


def _labelled_total(lines: list[str]) -> bool:
    return any(w in ln.upper() and _AMOUNT.search(ln) and not any(n in ln.upper() for n in _NOT_TOTAL)
               for ln in lines for w in _TOTAL_WORDS)


def _find_merchant(lines: list[str]) -> tuple[str | None, int]:
    head = lines[:10]
    for i, ln in enumerate(head):
        if _COMPANY_HINT.search(ln):
            return ln.strip(), i
    for i, ln in enumerate(head):
        if len(re.findall(r"[A-Za-z]", ln)) >= 4 and not _SKIP_LINE.search(ln):
            return ln.strip(), i
    return None, -1


def _find_address(lines: list[str], start: int) -> str | None:
    parts = []
    for ln in lines[start + 1:start + 7]:
        if _ADDRESS_END.search(ln):
            break
        if re.search(r"\d", ln) or len(parts) > 0 or re.search(r"(JALAN|JLN|ROAD|STREET|KÜÇ|PROSPEKT|TAMAN|NO\.?\s)", ln, re.I):
            parts.append(ln.strip())
    return ", ".join(parts) if parts else None


def extract_tesseract(img: np.ndarray) -> dict:
    text = pytesseract.image_to_string(_prepare(img), lang="eng", config="--psm 4")
    lines = [ln for ln in (l.strip() for l in text.splitlines()) if ln]
    merchant, m_idx = _find_merchant(lines)
    total = _find_total(lines)
    # second pass on a binarised image when the first one found no labelled total
    # (typical for phone photos with uneven light)
    second = pytesseract.image_to_string(_prepare(img, binarise=True), lang="eng", config="--psm 6")
    second_lines = [ln for ln in (l.strip() for l in second.splitlines()) if ln]
    if not _labelled_total(lines) and _labelled_total(second_lines):
        total = _find_total(second_lines)
        text += "\n" + second
    result = {
        "merchant": merchant,
        "date": parse_date(text),
        "address": _find_address(lines, m_idx) if m_idx >= 0 else None,
        "total": total,
        "currency": _guess_currency(text),
        "items": None,  # line items need layout analysis: left to the Claude engine
        "receipt_number": _find_receipt_no(text),
        "raw_text": text,
        "engine": "tesseract",
    }
    result["uncertain_fields"] = [f for f in FIELDS if not result.get(f)]
    return result


def _guess_currency(text: str) -> str | None:
    up = text.upper()
    for code, keys in {"AZN": ["AZN", "₼", "MANAT"], "MYR": ["RM", "MYR"], "IDR": ["RP", "IDR"],
                       "USD": ["USD", "$"], "EUR": ["EUR", "€"]}.items():
        if any(re.search(rf"(?<![A-Z]){re.escape(k)}(?![A-Z])", up) for k in keys):
            return code
    return None


def _find_receipt_no(text: str) -> str | None:
    for line in text.splitlines():
        m = re.search(r"(?:INVOICE|RECEIPT|BILL|CHECK|ÇEK|QƏBZ|DOC)[ \t]*(?:NO|NUMBER|#|№)?[ \t]*[:.#]?[ \t]*"
                      r"([A-Z0-9\-/]*\d[A-Z0-9\-/]*)", line, re.I)
        if m and len(m.group(1)) >= 4:
            return m.group(1)
    return None


# ---------------------------------------------------------------- Claude
_SCHEMA = {
    "type": "object",
    "properties": {
        "merchant": {"type": ["string", "null"], "description": "Store/company name as printed"},
        "date": {"type": ["string", "null"], "description": "YYYY-MM-DD"},
        "address": {"type": ["string", "null"]},
        "total": {"type": ["string", "null"], "description": "Final amount paid, exactly as printed"},
        "currency": {"type": ["string", "null"], "description": "ISO code if visible, e.g. AZN"},
        "items": {"type": ["array", "null"], "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "qty": {"type": ["string", "null"]},
                           "price": {"type": ["string", "null"]}},
            "required": ["name", "qty", "price"], "additionalProperties": False}},
        "receipt_number": {"type": ["string", "null"]},
        "uncertain_fields": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["merchant", "date", "address", "total", "currency", "items", "receipt_number", "uncertain_fields"],
    "additionalProperties": False,
}
_PROMPT = (
    "You are the document-reading stage of a bank's back office. Read this receipt and transcribe it "
    "into the JSON schema. Copy values exactly as printed (amounts with their separators). Dates are "
    "day-first unless the receipt clearly shows otherwise; convert them to YYYY-MM-DD. 'total' is the "
    "final amount paid (not the subtotal). Use null for anything not printed or unreadable, and list "
    "fields you are unsure about in uncertain_fields."
)


def extract_claude(img: np.ndarray) -> dict:
    import anthropic

    ok, png = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Şəkil kodlaşdırıla bilmədi.")
    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=8000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": _SCHEMA}},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.standard_b64encode(png.tobytes()).decode()}},
            {"type": "text", "text": _PROMPT},
        ]}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Model sorğunu rədd etdi.")
    result = json.loads(next(b.text for b in response.content if b.type == "text"))
    result["raw_text"] = None
    result["engine"] = "claude"
    return result


# ---------------------------------------------------------------- checks
@dataclass
class ReceiptCheck:
    id: str
    title: str
    status: str   # PASS | WARN | FAIL
    detail: str


def check_receipt(r: dict, today: date | None = None) -> list[ReceiptCheck]:
    today = today or date.today()
    out: list[ReceiptCheck] = []
    labels = {"merchant": "Satıcı", "date": "Tarix", "address": "Ünvan", "total": "Yekun məbləğ"}

    found = [labels[f] for f in FIELDS if r.get(f)]
    missing = [labels[f] for f in FIELDS if not r.get(f)]
    out.append(ReceiptCheck("fields", "Əsas sahələrin oxunması",
                            "PASS" if not missing else ("WARN" if found else "FAIL"),
                            "Oxundu: " + (", ".join(found) or "heç biri")
                            + ("; oxunmadı: " + ", ".join(missing) if missing else "")))

    total_v = amount_value(r.get("total"))
    if total_v is None:
        out.append(ReceiptCheck("total", "Yekun məbləğ", "FAIL", "Yekun məbləğ tapılmadı"))
    elif total_v <= 0:
        out.append(ReceiptCheck("total", "Yekun məbləğ", "FAIL", f"Məbləğ müsbət deyil: {r.get('total')}"))
    else:
        out.append(ReceiptCheck("total", "Yekun məbləğ", "PASS", f"{r.get('total')} {r.get('currency') or ''}".strip()))

    d = r.get("date")
    if not d:
        out.append(ReceiptCheck("date", "Tarix", "WARN", "Tarix tapılmadı"))
    else:
        try:
            dd = date.fromisoformat(d)
            if dd > today:
                out.append(ReceiptCheck("date", "Tarix", "FAIL", f"Tarix gələcəkdədir: {dd:%d.%m.%Y}"))
            else:
                out.append(ReceiptCheck("date", "Tarix", "PASS", f"{dd:%d.%m.%Y}"))
        except ValueError:
            out.append(ReceiptCheck("date", "Tarix", "WARN", f"Tarix formatı tanınmadı: {d}"))

    items = r.get("items") or []
    if items and total_v:
        s = sum(amount_value(i.get("price")) or 0 for i in items)
        if s and abs(s - total_v) / total_v <= 0.02:
            out.append(ReceiptCheck("items_sum", "Mal/xidmət cəmi ↔ yekun", "PASS", f"Cəm {s:g} ≈ yekun {total_v:g}"))
        elif s:
            out.append(ReceiptCheck("items_sum", "Mal/xidmət cəmi ↔ yekun", "WARN",
                                    f"Cəm {s:g} ≠ yekun {total_v:g} (vergi, endirim və ya oxuma səhvi ola bilər)"))
    return out


def decide_receipt(checks: list[ReceiptCheck]) -> str:
    if any(c.status == "FAIL" for c in checks):
        return "UNREADABLE" if any(c.id in ("fields", "total") and c.status == "FAIL" for c in checks) else "REVIEW"
    return "READ" if all(c.status == "PASS" for c in checks) else "REVIEW"


DECISION_AZ = {"READ": "Oxundu", "REVIEW": "Əlavə yoxlama", "UNREADABLE": "Oxunmadı"}


def run(image_bytes: bytes, engine: str = "tesseract") -> dict:
    t0 = time.perf_counter()
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Şəkil oxunmadı (dəstəklənməyən format).")
    data = extract_claude(img) if engine == "claude" else extract_tesseract(img)
    data["total_value"] = amount_value(data.get("total"))
    checks = check_receipt(data)
    decision = decide_receipt(checks)
    return {"engine": engine, "extracted": data, "checks": [asdict(c) for c in checks],
            "decision": decision, "decision_az": DECISION_AZ[decision], "image": img,
            "seconds": round(time.perf_counter() - t0, 2)}


def normalise_truth_date(s: str | None) -> str | None:
    return parse_date(s) if s else None


def merchant_key(s: str | None) -> str:
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


__all__ = ["run", "parse_date", "amount_value", "digits", "normalise_truth_date", "merchant_key",
           "DECISION_AZ", "datetime"]
