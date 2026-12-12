"""MRZ (Machine Readable Zone) helpers for TD1 ID cards (ICAO Doc 9303).

A TD1 MRZ is 3 lines x 30 characters:
  line 1: doc type(2) + issuing country(3) + doc number(9) + check(1) + optional data(15)
  line 2: birth YYMMDD(6) + check(1) + sex(1) + expiry YYMMDD(6) + check(1)
          + nationality(3) + optional(11) + composite check(1)
  line 3: SURNAME<<GIVEN<NAMES
"""
from __future__ import annotations

from datetime import date

_WEIGHTS = (7, 3, 1)

# Azerbaijani letters -> MRZ Latin letters
_TRANSLIT = str.maketrans({
    "Ə": "A", "ə": "A", "Ş": "S", "ş": "S", "Ç": "C", "ç": "C",
    "Ğ": "G", "ğ": "G", "Ö": "O", "ö": "O", "Ü": "U", "ü": "U",
    "İ": "I", "ı": "I", "i": "I",
})


def _char_value(c: str) -> int:
    if c.isdigit():
        return int(c)
    if "A" <= c <= "Z":
        return ord(c) - ord("A") + 10
    return 0  # '<' and anything unexpected


def check_digit(data: str) -> str:
    """ICAO 9303 check digit: weights 7,3,1 repeating, sum mod 10."""
    total = sum(_char_value(c) * _WEIGHTS[i % 3] for i, c in enumerate(data))
    return str(total % 10)


def to_mrz_text(s: str) -> str:
    s = s.translate(_TRANSLIT).upper()
    return "".join(c if ("A" <= c <= "Z" or c.isdigit()) else "<" for c in s)


def _pad(s: str, n: int) -> str:
    return (s + "<" * n)[:n]


def _yymmdd(d: date) -> str:
    return d.strftime("%y%m%d")


def build_td1(doc_number: str, fin: str, birth: date, sex: str, expiry: date,
              surname: str, given: str, country: str = "AZE") -> list[str]:
    doc = _pad(to_mrz_text(doc_number), 9)
    l1 = "ID" + country + doc + check_digit(doc) + _pad(to_mrz_text(fin), 15)
    b, e = _yymmdd(birth), _yymmdd(expiry)
    l2_core = b + check_digit(b) + sex + e + check_digit(e) + country + "<" * 11
    composite = check_digit(l1[5:30] + l2_core[0:7] + l2_core[8:15] + l2_core[18:29])
    l2 = l2_core + composite
    name = to_mrz_text(surname) + "<<" + to_mrz_text(given).replace(" ", "<")
    l3 = _pad(name, 30)
    return [l1, l2, l3]


def _parse_yymmdd(s: str, future: bool) -> date | None:
    try:
        yy, mm, dd = int(s[0:2]), int(s[2:4]), int(s[4:6])
    except ValueError:
        return None
    this_yy = date.today().year % 100
    if future:  # expiry dates: assume 20xx
        year = 2000 + yy
    else:       # birth dates: in the past
        year = 2000 + yy if yy <= this_yy else 1900 + yy
    try:
        return date(year, mm, dd)
    except ValueError:
        return None


def clean_lines(raw: list[str] | str) -> list[str] | None:
    """Normalise OCR output into 3 lines of 30 chars, or None if not a TD1 MRZ."""
    if isinstance(raw, str):
        raw = raw.splitlines()
    lines = []
    for ln in raw:
        ln = ln.strip().upper().replace(" ", "").replace("«", "<")
        if len(ln) >= 25 and ("<" in ln or ln[:2] == "ID"):
            lines.append(_pad(ln, 30)[:30])
    if len(lines) < 3:
        return None
    # take the three lines starting at the one beginning with "I"
    for i in range(len(lines) - 2):
        if lines[i].startswith("I"):
            return lines[i:i + 3]
    return lines[-3:]


_TO_DIGIT = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "T": "1",
                           "Z": "2", "S": "5", "B": "8", "G": "6", "A": "4"})
# letter <-> digit look-alikes that OCR commonly swaps
_CONFUSABLE = {"Q": "0", "D": "0", "E": "6", "L": "4", "4": "L", "I": "1", "1": "I", "O": "0", "0": "O", "S": "5", "5": "S",
               "B": "8", "8": "B", "Z": "2", "2": "Z", "G": "6", "6": "G", "T": "1"}


def _fill_after_run(line: str, start: int) -> str:
    """Once a '<<<' filler run starts (after `start`), everything after it is filler."""
    i = line.find("<<<", start)
    return line if i < 0 else line[:i] + "<" * (len(line) - i)


def correct_ocr(lines: list[str]) -> tuple[list[str], list[str]]:
    """Fix typical OCR mistakes using the fixed MRZ layout and its check digits.

    Only *letters* are turned into digits in numeric positions, never digit -> digit,
    so a forged check digit cannot be 'corrected' into a valid one.
    Returns (lines, list of corrections made).
    """
    l1, l2, l3 = (list(x) for x in lines)
    notes: list[str] = []
    if l1[0] in "T1L":
        l1[0] = "I"
    # numeric positions
    for idx in [14]:
        l1[idx] = l1[idx].translate(_TO_DIGIT)
    for idx in list(range(0, 7)) + list(range(8, 15)) + [29]:
        l2[idx] = l2[idx].translate(_TO_DIGIT)
    if l2[7] not in "MF<":
        l2[7] = "<"
    l1s, l2s, l3s = "".join(l1), "".join(l2), "".join(l3)
    l1s = _fill_after_run(l1s, 15)
    l2s = l2s[:18] + l2s[18:29].replace("K", "<") + l2s[29]
    first = l3s.find("<<")
    l3s = _fill_after_run(l3s, first + 2 if first >= 0 else 0)

    def try_swaps(line: str, positions: range, ok) -> str:
        """Try single look-alike swaps until the given check passes."""
        if ok(line):
            return line
        for pos in positions:
            ch = line[pos]
            if ch in _CONFUSABLE:
                cand = line[:pos] + _CONFUSABLE[ch] + line[pos + 1:]
                if ok(cand):
                    notes.append(f"MRZ sətir 1, mövqe {pos + 1}: '{ch}' → '{_CONFUSABLE[ch]}' "
                                 "(yoxlama rəqəmi ilə düzəldildi)")
                    return cand
        return line

    # document number has its own check digit (position 15)
    l1s = try_swaps(l1s, range(5, 14), lambda a: check_digit(a[5:14]) == a[14])
    # optional data (FİN) has no own check digit, only the composite one
    l1s = try_swaps(l1s, range(15, 30),
                    lambda a: check_digit(a[5:30] + l2s[0:7] + l2s[8:15] + l2s[18:29]) == l2s[29])
    fixed = [l1s, l2s, l3s]
    if fixed != list(lines):
        notes.insert(0, "MRZ-də OCR səhvləri mövqe qaydaları ilə düzəldildi")
    return fixed, notes


def parse_td1(lines: list[str]) -> dict:
    """Parse a TD1 MRZ and validate every check digit."""
    l1, l2, l3 = lines
    doc = l1[5:14]
    birth, expiry = l2[0:6], l2[8:14]
    names = l3.split("<<", 1)
    surname = names[0].replace("<", " ").strip()
    given = names[1].replace("<", " ").strip() if len(names) > 1 else ""
    checks = {
        "document_number": check_digit(doc) == l1[14],
        "birth_date": check_digit(birth) == l2[6],
        "expiry_date": check_digit(expiry) == l2[14],
        "composite": check_digit(l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29]) == l2[29],
    }
    b, e = _parse_yymmdd(birth, future=False), _parse_yymmdd(expiry, future=True)
    return {
        "document_type": l1[0:2].replace("<", ""),
        "country": l1[2:5],
        "document_number": doc.replace("<", ""),
        "fin": l1[15:30].replace("<", ""),
        "birth_date": b.isoformat() if b else None,
        "sex": l2[7],
        "expiry_date": e.isoformat() if e else None,
        "nationality": l2[15:18],
        "surname": surname,
        "given_names": given,
        "checks": checks,
        "valid": all(checks.values()),
        "lines": [l1, l2, l3],
    }


def _looks_alike(a: str, b: str) -> bool:
    return a == b or _CONFUSABLE.get(a) == b or _CONFUSABLE.get(b) == a


def repair_with_printed_fin(lines: list[str], printed_fin: str | None) -> tuple[list[str], str | None]:
    """Cross-check the MRZ FİN against the FİN read from the printed field.

    The composite check digit is only mod 10, so a wrongly read FİN can pass it
    by chance. If the two readings differ only by look-alike characters (0/O, 1/I/T,
    4/L ...) and the printed reading (or a one-character look-alike variant of it)
    also passes the composite check, we trust that one.
    """
    if not printed_fin:
        return lines, None
    l1, l2 = lines[0], lines[1]
    mrz_fin = l1[15:30].rstrip("<")
    printed = to_mrz_text(printed_fin)
    if printed == mrz_fin or abs(len(mrz_fin) - len(printed)) > 1:
        return lines, None
    if len(mrz_fin) == len(printed) and not all(_looks_alike(x, y) for x, y in zip(mrz_fin, printed)):
        return lines, None
    candidates = [printed] + [printed[:i] + _CONFUSABLE[c] + printed[i + 1:]
                              for i, c in enumerate(printed) if c in _CONFUSABLE]
    for fin in candidates:
        cand = l1[:15] + _pad(fin, 15)
        if check_digit(cand[5:30] + l2[0:7] + l2[8:15] + l2[18:29]) == l2[29]:
            return [cand, l2, lines[2]], (f"MRZ FİN ({mrz_fin}) çap olunmuş FİN ({printed_fin}) ilə "
                                          f"tutuşduruldu → {fin} (yoxlama rəqəmi təsdiqlədi)")
    return lines, None


def correct_name(printed: str | None, mrz_name: str | None,
                 mrz_truncated: bool = False) -> tuple[str | None, str | None]:
    """Correct an OCR-read printed name with the name from MRZ line 3.

    Names have no check digit, but the MRZ is read with an A-Z only whitelist in an
    OCR-B-like font, so it is far more reliable than the free-text printed zone.
    Alignment is done on the transliterated form (Ə->A, Ş->S ... is one-to-one, so
    positions match the printed text):
      * letters that agree are kept as printed (so ə, ş, ü stay when they were read)
      * letters that disagree are taken from the MRZ (H/M, v/y, rn/m ...)
      * a printed tail beyond the MRZ is kept only if MRZ line 3 was full (name cut off)
      * if the printed reading is garbled (similarity < 60%), the MRZ name is used
    The name *check* in rules.py still compares the raw printed reading with the MRZ,
    so this correction cannot hide a tampered name.
    Returns (corrected name, note) – note is None when nothing changed.
    """
    from difflib import SequenceMatcher

    mrz_name = (mrz_name or "").replace("<", " ").strip()
    if not mrz_name:
        return printed, None
    if not printed:
        return mrz_name.title(), f"Ad MRZ-dən götürüldü: '{mrz_name.title()}'"
    a, b = to_mrz_text(printed), to_mrz_text(mrz_name)
    sm = SequenceMatcher(None, a, b, autojunk=False)
    if sm.ratio() < 0.6:  # printed reading is garbled: the MRZ is the reliable one
        return mrz_name.title(), f"Ad oxunmadı ('{printed}'), MRZ-dən götürüldü: '{mrz_name.title()}'"

    def styled(src: str, at: int) -> str:
        # match the printed text's case (names are printed in title case)
        upper = at == 0 or (at < len(printed) and printed[at].isupper())
        return src.upper() if upper else src.lower()

    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            out.append(printed[i1:i2])
        elif op == "replace" and i2 - i1 == j2 - j1:
            out.extend(styled(b[j], i) for i, j in zip(range(i1, i2), range(j1, j2)))
        elif op == "delete":
            if mrz_truncated and i2 == len(a) and j1 == len(b):
                out.append(printed[i1:i2])  # MRZ was truncated: keep the printed tail
        else:  # insert, or replace with different length: take the MRZ letters
            out.append("".join(styled(c, i1) for c in b[j1:j2]))
    fixed = "".join(out).replace("<", " ").strip()
    if fixed == printed:
        return printed, None
    return fixed, f"Ad MRZ ilə düzəldildi: '{printed}' → '{fixed}'"
