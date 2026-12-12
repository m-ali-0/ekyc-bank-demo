"""Stages 4-8: bank rule checks, risk score and final decision.

Every check cites the Azerbaijani legal basis it implements (see docs/regulations.md):
  * ƏL/TMM Qanunu – AML/CFT law ("Cinayət yolu ilə əldə edilmiş əmlakın leqallaşdırılmasına
    və terrorçuluğun maliyyələşdirilməsinə qarşı mübarizə haqqında"), 2022
  * MB 04/2 – CBAR "Bank hesablarının açılması, aparılması və bağlanması Qaydası" (04.02.2022)
  * MB 44/5 – CBAR "Məsafədən hesabların açılması Qaydası" (16.12.2025)

Each check returns PASS, WARN (adds risk points) or FAIL (hard rule).
Decision:
  any FAIL           -> REJECTED   (Rədd edildi)
  risk score <= 20   -> APPROVED   (Təsdiqləndi)
  risk score <= 50   -> REVIEW     (Əlavə yoxlama)
  risk score  > 50   -> REJECTED
If the photo quality is poor, "reading" failures (checksum, printed vs MRZ
mismatch) are downgraded to warnings and the decision is at most REVIEW with
a request to retake the photo: a bad photo is not proof of fraud.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date
from difflib import SequenceMatcher

from .mrz import _looks_alike, parse_td1, to_mrz_text

APPROVE_MAX = 20
REVIEW_MAX = 50
MIN_AGE = 18

FIN_RE = re.compile(r"^[A-Z0-9]{7}$")
DOC_RE = re.compile(r"^(AA\d{7}|AZE\d{8})$")


# legal basis per check (clause numbers as in the official texts)
LAW = {
    "quality": "MB 44/5, 5.5 (görüntü tələbləri); MB 04/2, video eyniləşdirmə tələbləri 7.2.3",
    "required_fields": "MB 04/2, Əlavə 1, b. 2–5 (ad, soyad, ata adı, doğum tarixi, cins, FİN)",
    "mrz_read": "ICAO Doc 9303 (texniki standart)",
    "mrz_checksum": "ICAO Doc 9303; MB 04/2, 7.1.1 (təhrif olunmuş məlumat)",
    "mrz_vs_printed": "MB 04/2, 7.1.1 (ziddiyyətli məlumat); ƏL/TMM Qanunu, 4.4.1",
    "name_match": "MB 04/2, Əlavə 1, b. 2",
    "expiry": "MB 04/2, 7.1.1 və video eyniləşdirmə tələbləri 7.2.7 (sənədin etibarlılığı)",
    "age": "MB 44/5, 4.5 (fəaliyyət qabiliyyəti) və 3.2 (qanuni nümayəndə)",
    "date_logic": "MB 04/2, 7.1.1 (ziddiyyətli məlumat)",
    "fin_format": "MB 04/2, Əlavə 1, b. 5 (fərdi identifikasiya nömrəsi)",
    "doc_format": "MB 04/2, Əlavə 1, b. 5 (sənədin seriyası və nömrəsi)",
    "ocr_confidence": "ƏL/TMM Qanunu, 4.4.1 (etibarlı mənbə əsasında verifikasiya)",
}


@dataclass
class Check:
    id: str
    title: str
    status: str          # PASS | WARN | FAIL | SKIP
    points: int
    detail: str
    law: str = ""


def _age(birth: date, today: date) -> int:
    return today.year - birth.year - ((today.month, today.day) < (birth.month, birth.day))


def _d(s: str | None) -> date | None:
    try:
        return date.fromisoformat(s) if s else None
    except ValueError:
        return None


def run_checks(extracted: dict, quality: dict, today: date | None = None) -> list[Check]:
    today = today or date.today()
    poor_photo = not quality["ok"]
    out: list[Check] = []

    def add(id_, title, status, points=0, detail=""):
        out.append(Check(id_, title, status, points, detail, LAW.get(id_, "")))

    def reading_fail(id_, title, detail):
        """A failure that could also be caused by a bad photo."""
        if poor_photo:
            add(id_, title, "WARN", 25, detail + " (şəkil keyfiyyəti zəif olduğu üçün xəbərdarlıq kimi qəbul edildi)")
        else:
            add(id_, title, "FAIL", 0, detail)

    # 1. image quality
    if quality["ok"]:
        add("quality", "Şəkil keyfiyyəti", "PASS", 0,
            f"Kəskinlik {quality['sharpness']}, parlaqlıq {quality['brightness']}")
    else:
        add("quality", "Şəkil keyfiyyəti", "WARN", 25, "; ".join(quality["issues"]))

    # 1b. data required by CBAR 04/2 Annex 1 (items 2, 3, 5)
    required = {"surname": "Soyad", "given_name": "Ad", "father_name": "Ata adı",
                "birth_date": "Doğum tarixi", "sex": "Cins"}
    missing_req = [label for key, label in required.items() if not extracted.get(key)]
    if not extracted.get("fin") and not extracted.get("document_number"):
        missing_req.append("FİN və ya sənədin seriya/nömrəsi")
    if missing_req:
        add("required_fields", "Tələb olunan məlumatların tamlığı", "WARN", min(10 * len(missing_req), 30),
            "Sənəddən oxunmadı (əl ilə daxil edilməli və ya yoxlanılmalıdır): " + ", ".join(missing_req))
    else:
        add("required_fields", "Tələb olunan məlumatların tamlığı", "PASS", 0,
            "Ad, soyad, ata adı, doğum tarixi, cins, FİN/sənəd nömrəsi mövcuddur")

    # 2. MRZ present + check digits
    mrz = None
    if not extracted.get("mrz"):
        add("mrz_read", "MRZ oxunması", "WARN", 30, "MRZ zonası oxunmadı")
    else:
        mrz = parse_td1(extracted["mrz"])
        add("mrz_read", "MRZ oxunması", "PASS", 0, " / ".join(mrz["lines"]))
        bad = [k for k, ok in mrz["checks"].items() if not ok]
        names = {"document_number": "sənəd nömrəsi", "birth_date": "doğum tarixi",
                 "expiry_date": "bitmə tarixi", "composite": "ümumi (composite)"}
        if bad:
            reading_fail("mrz_checksum", "MRZ yoxlama rəqəmləri (ICAO 9303)",
                         "Səhv yoxlama rəqəmi: " + ", ".join(names[b] for b in bad))
        else:
            add("mrz_checksum", "MRZ yoxlama rəqəmləri (ICAO 9303)", "PASS", 0, "4/4 yoxlama rəqəmi düzgündür")

    # 3. printed fields vs MRZ
    if mrz:
        pairs = [("birth_date", "Doğum tarixi"), ("expiry_date", "Bitmə tarixi"),
                 ("document_number", "Sənəd nömrəsi"), ("fin", "FİN")]
        mismatches, lookalike, missing = [], [], []
        for key, label in pairs:
            printed = extracted.get(key)
            if not printed:
                missing.append(label)
                continue
            a, b = str(printed).upper(), str(mrz[key]).upper()
            if a == b:
                continue
            if len(a) == len(b) and all(_looks_alike(x, y) for x, y in zip(a, b)):
                lookalike.append(f"{label}: '{printed}' ~ '{mrz[key]}'")  # e.g. O vs 0: OCR doubt
            elif key in ("fin", "document_number") and mrz["valid"] and \
                    SequenceMatcher(None, a, b).ratio() >= 0.75:
                # letters+digits are where OCR struggles most; the MRZ value is protected by
                # check digits, so a near-match is treated as OCR doubt, not forgery.
                # Dates stay strict: changing a date is the typical forgery.
                lookalike.append(f"{label}: çap '{printed}' ≈ MRZ '{mrz[key]}'")
            else:
                mismatches.append(f"{label}: çap '{printed}' ≠ MRZ '{mrz[key]}'")
        if mismatches:
            reading_fail("mrz_vs_printed", "Çap olunmuş məlumat ↔ MRZ uyğunluğu", "; ".join(mismatches))
        elif lookalike:
            add("mrz_vs_printed", "Çap olunmuş məlumat ↔ MRZ uyğunluğu", "WARN", 15,
                "Kiçik fərq (ehtimal ki, OCR səhvi; MRZ yoxlama rəqəmləri düzgündür): " + "; ".join(lookalike))
        elif missing:
            # fail closed: if a date could not be cross-checked, a forged date could slip
            # through, so the application must not be approved automatically
            critical = [m for m in missing if m in ("Doğum tarixi", "Bitmə tarixi")]
            if critical:
                add("mrz_vs_printed", "Çap olunmuş məlumat ↔ MRZ uyğunluğu", "WARN", 25,
                    "Kritik sahə müqayisə edilə bilmədi (avtomatik təsdiq mümkün deyil): "
                    + ", ".join(missing))
            else:
                add("mrz_vs_printed", "Çap olunmuş məlumat ↔ MRZ uyğunluğu", "WARN", 10,
                    "Oxunmayan sahələr: " + ", ".join(missing))
        else:
            add("mrz_vs_printed", "Çap olunmuş məlumat ↔ MRZ uyğunluğu", "PASS", 0,
                "Doğum tarixi, bitmə tarixi, sənəd nömrəsi və FİN üst-üstə düşür")

        # name: OCR of Azerbaijani letters is unreliable, so compare loosely
        # compare the RAW printed reading: the displayed name may already be corrected from the MRZ
        raw = extracted.get("printed_names_raw") or extracted
        printed_name = to_mrz_text(f"{raw.get('surname') or ''}<<{raw.get('given_name') or ''}")
        mrz_name = to_mrz_text(f"{mrz['surname']}<<{mrz['given_names']}")
        sim = SequenceMatcher(None, printed_name, mrz_name).ratio()
        if sim >= 0.7:
            add("name_match", "Ad/soyad ↔ MRZ", "PASS", 0, f"Oxşarlıq {sim:.0%}")
        else:
            add("name_match", "Ad/soyad ↔ MRZ", "WARN", 10,
                f"Oxşarlıq {sim:.0%}: çap '{printed_name}' vs MRZ '{mrz_name}'")

    # best available values for the business rules: MRZ (checksummed) first
    def best(key):
        # FİN is only covered by the composite check digit
        check = "composite" if key == "fin" else key
        if mrz and mrz["checks"].get(check, True) and mrz.get(key):
            return mrz[key]
        return extracted.get(key)

    birth, expiry = _d(best("birth_date")), _d(best("expiry_date"))
    issue = _d(extracted.get("issue_date"))
    fin, doc = best("fin"), best("document_number")

    # 4. expiry
    if not expiry:
        add("expiry", "Sənədin etibarlılıq müddəti", "WARN", 20, "Bitmə tarixi müəyyən edilmədi")
    elif expiry < today:
        add("expiry", "Sənədin etibarlılıq müddəti", "FAIL", 0, f"Sənədin müddəti {expiry:%d.%m.%Y} tarixində bitib")
    elif (expiry - today).days <= 30:
        add("expiry", "Sənədin etibarlılıq müddəti", "WARN", 5,
            f"Sənədin müddəti {(expiry - today).days} gün sonra bitir ({expiry:%d.%m.%Y})")
    else:
        add("expiry", "Sənədin etibarlılıq müddəti", "PASS", 0, f"Etibarlıdır: {expiry:%d.%m.%Y}")

    # 5. age
    if not birth:
        add("age", f"Yaş ({MIN_AGE}+)", "WARN", 20, "Doğum tarixi müəyyən edilmədi")
    else:
        age = _age(birth, today)
        if age < MIN_AGE:
            add("age", f"Yaş ({MIN_AGE}+)", "FAIL", 0,
                f"Müştəri {age} yaşındadır: tam fəaliyyət qabiliyyəti yoxdur. Hesab yalnız qanuni nümayəndə "
                f"(valideyn, övladlığa götürən və ya qəyyum) vasitəsilə açıla bilər")
        elif age > 110:
            add("age", f"Yaş ({MIN_AGE}+)", "WARN", 30, f"Qeyri-real yaş: {age}")
        else:
            add("age", f"Yaş ({MIN_AGE}+)", "PASS", 0, f"{age} yaş")

    # 6. date logic
    problems = []
    if issue and issue > today:
        problems.append("verilmə tarixi gələcəkdədir")
    if issue and birth and issue <= birth:
        problems.append("verilmə tarixi doğum tarixindən əvvəldir")
    if issue and expiry and expiry <= issue:
        problems.append("bitmə tarixi verilmə tarixindən əvvəldir")
    if problems:
        add("date_logic", "Tarixlərin məntiqi ardıcıllığı", "WARN", 30, "; ".join(problems))
    elif issue:
        add("date_logic", "Tarixlərin məntiqi ardıcıllığı", "PASS", 0, "Doğum < verilmə < bitmə")
    else:
        add("date_logic", "Tarixlərin məntiqi ardıcıllığı", "WARN", 5, "Verilmə tarixi oxunmadı")

    # 7. formats
    if not fin:
        add("fin_format", "FİN formatı (7 simvol, A-Z/0-9)", "WARN", 15, "FİN oxunmadı")
    elif FIN_RE.match(fin):
        add("fin_format", "FİN formatı (7 simvol, A-Z/0-9)", "PASS", 0, fin)
    else:
        readings = {r.upper() for r in (extracted.get("fin"), mrz and mrz.get("fin")) if r}
        if "fin" in extracted.get("uncertain_fields", []):
            add("fin_format", "FİN formatı (7 simvol, A-Z/0-9)", "WARN", 25,
                f"FİN '{fin}' formata uyğun deyil, lakin OCR bu sahəni etibarsız oxuyub: əl ilə yoxlanılmalıdır")
        elif len(readings) > 1 and any(FIN_RE.match(r) for r in readings):
            # the two readings disagree and one of them is valid: OCR doubt
            add("fin_format", "FİN formatı (7 simvol, A-Z/0-9)", "WARN", 15,
                f"Oxunuşlar fərqlidir: {', '.join(sorted(readings))}")
        else:
            reading_fail("fin_format", "FİN formatı (7 simvol, A-Z/0-9)", f"Yanlış FİN formatı: '{fin}'")

    if not doc:
        add("doc_format", "Sənəd nömrəsi formatı", "WARN", 15, "Sənəd nömrəsi oxunmadı")
    elif DOC_RE.match(doc):
        add("doc_format", "Sənəd nömrəsi formatı", "PASS", 0, doc)
    else:
        reading_fail("doc_format", "Sənəd nömrəsi formatı", f"Yanlış format: '{doc}' (gözlənilir AA1234567)")

    # 8. OCR confidence
    # only fields that WERE read but with low confidence (missing ones are penalised above)
    unsure = [f for f in extracted.get("uncertain_fields", [])
              if f not in ("surname", "given_name", "father_name") and extracted.get(f)]
    if unsure:
        add("ocr_confidence", "OCR etibarlılığı", "WARN", min(5 * len(unsure), 20),
            "Etibarsız oxunan sahələr: " + ", ".join(unsure))
    else:
        add("ocr_confidence", "OCR etibarlılığı", "PASS", 0, "Bütün əsas sahələr inamla oxundu")

    return out


def decide(checks: list[Check]) -> dict:
    fails = [c for c in checks if c.status == "FAIL"]
    score = sum(c.points for c in checks)
    poor_photo = any(c.id == "quality" and c.status != "PASS" for c in checks)
    retake = False
    if fails:
        decision = "REJECTED"
    elif poor_photo:
        # a bad photo is not evidence of fraud: ask for a new photo / manual review
        decision, retake = "REVIEW", True
    elif score <= APPROVE_MAX:
        decision = "APPROVED"
    elif score <= REVIEW_MAX:
        decision = "REVIEW"
    else:
        decision = "REJECTED"
    reasons = [f"{c.title}: {c.detail} [{c.law}]" for c in fails] or \
              [f"{c.title}: {c.detail} [{c.law}]" for c in checks if c.status == "WARN"]
    if retake:
        reasons.insert(0, "Şəkil keyfiyyəti zəifdir: müştəridən sənədin şəklini yenidən çəkməsi xahiş olunur")
    if decision == "REJECTED":
        # AML law 4.14 / CBAR 04/2 7.1: no account if due diligence cannot be completed;
        # CBAR video-ID requirements 7.1: the customer is told the reasons
        reasons.append("Hüquqi əsas: ƏL/TMM Qanunu 4.14 və MB 04/2 7.1 – müştəri uyğunluğu tədbirləri "
                       "tamamlanmadıqda hesab açılmır; imtinanın səbəbi müştəriyə bildirilir (MB 04/2, 7.2)")
    return {"decision": decision, "risk_score": score, "reasons": reasons, "retake_photo": retake,
            "checks": [asdict(c) for c in checks]}
