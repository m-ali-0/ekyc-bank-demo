"""eKYC Demo – Bank sektorunda şəxsiyyət vəsiqəsinin avtomatik yoxlanılması (Komanda 2).

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from kyc import ocr
from kyc import receipt as receipt_mod
from kyc.pipeline import run

ROOT = Path(__file__).parent
SAMPLES = ROOT / "data" / "samples"
RECEIPTS = ROOT / "data" / "receipts"
RECEIPT_CREDIT = {"sroie": "ICDAR 2019 SROIE, CC BY 4.0", "cord": "CORD v2 (NAVER Clova), CC BY 4.0"}
LOGS = ROOT / "logs"

st.set_page_config(page_title="eKYC Demo – Komanda 2", page_icon="🪪", layout="wide")

st.markdown("""
<style>
.decision {padding: 18px 22px; border-radius: 12px; color: white; margin-bottom: 8px;}
.decision h2 {margin: 0; color: white;}
.decision p {margin: 4px 0 0 0; opacity: .9;}
.APPROVED, .READ {background: #1f8a4c;} .REVIEW {background: #c98a06;} .REJECTED, .UNREADABLE {background: #b3261e;}
.step {font-weight: 600;}
</style>
""", unsafe_allow_html=True)

STATUS_ICON = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌", "SKIP": "➖"}
DECISION_ICON = {"APPROVED": "✅", "REVIEW": "⚠️", "REJECTED": "❌", "READ": "✅", "UNREADABLE": "❌"}
FIELD_AZ = {
    "surname": "Soyad", "given_name": "Ad", "father_name": "Ata adı", "birth_date": "Doğum tarixi",
    "sex": "Cins", "document_number": "Sənəd nömrəsi", "fin": "FİN",
    "issue_date": "Verilmə tarixi", "expiry_date": "Bitmə tarixi",
}


def mask(value: str | None, keep: int = 3) -> str | None:
    if not value:
        return value
    return value[:keep] + "•" * max(len(value) - keep, 0)


def masked_extracted(ex: dict, on: bool) -> dict:
    if not on:
        return ex
    ex = dict(ex)
    ex["fin"] = mask(ex.get("fin"))
    ex["document_number"] = mask(ex.get("document_number"), 4)
    if ex.get("mrz"):
        ex["mrz"] = ["(maskalanıb)"] * 3
    return ex


def write_audit_log(report: dict, source: str) -> Path:
    """Audit trail without personal data: decision, score, check statuses only."""
    LOGS.mkdir(exist_ok=True)
    entry = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "engine": report["engine"],
        "decision": report["decision"],
        "risk_score": report["risk_score"],
        "checks": {c["id"]: c["status"] for c in report["checks"]},
        "processing_seconds": report["timings"]["total"],
    }
    path = LOGS / "audit_log.jsonl"
    with path.open("a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return path


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Parametrlər")
    doc_type = st.radio("Sənəd növü", ["Şəxsiyyət vəsiqəsi", "Qəbz / ödəniş çeki"])
    is_receipt = doc_type != "Şəxsiyyət vəsiqəsi"
    engines = ocr.available_engines()
    labels = {"claude": "Claude (vizual dil modeli)", "tesseract": "Tesseract (klassik OCR, offline)"}
    if not engines:
        st.error("Heç bir OCR mühərriki tapılmadı. Tesseract quraşdırın: `brew install tesseract`")
        st.stop()
    engine = st.radio("OCR mühərriki", engines, format_func=labels.get)
    if "claude" not in engines:
        st.caption("Claude mühərrikini aktivləşdirmək üçün: `ant auth login` və ya `ANTHROPIC_API_KEY` təyin edin.")

    st.divider()
    source_type = st.radio("Sənəd mənbəyi", ["Nümunə sənəd", "Fayl yüklə", "Kamera"])
    image_bytes, source_name = None, None
    if source_type == "Nümunə sənəd":
        files = (sorted(RECEIPTS.glob("*/samples/*.*"), key=lambda p: (p.parts[-3] != "sroie", p.name)) if is_receipt else sorted(SAMPLES.glob("*.png")))
        if not files:
            st.warning("Nümunə yoxdur. Əvvəlcə işə salın: "
                       + ("`python data/receipt_data.py`" if is_receipt else "`python data/generate_ids.py`"))
        else:
            choice = st.selectbox("Nümunə", files, format_func=lambda p: p.stem.replace("_", " "))
            image_bytes, source_name = choice.read_bytes(), choice.name
    elif source_type == "Fayl yüklə":
        up = st.file_uploader("Qəbzin şəkli" if is_receipt else "Şəxsiyyət vəsiqəsinin şəkli",
                              type=["png", "jpg", "jpeg"])
        if up:
            image_bytes, source_name = up.getvalue(), up.name
    else:
        cam = st.camera_input("Qəbzi kameraya tutun" if is_receipt else "Vəsiqəni kameraya tutun")
        if cam:
            image_bytes, source_name = cam.getvalue(), "camera"

    st.divider()
    do_mask = st.toggle("Şəxsi məlumatları maskala", value=False,
                        help="FİN və sənəd nömrəsinin bir hissəsini gizlədir (məxfilik)")
    st.caption("⚠️ Yalnız saxta (nümunə) sənədlərlə istifadə edin. Real şəxsi məlumat yükləməyin.")

# ------------------------------------------------------------------ receipts
def render_receipt(image_bytes: bytes, engine: str, source_name: str | None) -> None:
    st.title("🧾 Qəbz oxuma: şəkil → JSON")
    st.caption("Komanda 2 · Qəbz və ya ödəniş çekinin şəkli → OCR → strukturlaşdırılmış JSON → əsas yoxlamalar")
    if not image_bytes:
        st.info("Soldakı paneldən nümunə qəbz seçin, şəkil yükləyin və ya kamera ilə çəkin.")
        st.stop()
    try:
        with st.spinner("Qəbz oxunur..."):
            rep = receipt_mod.run(image_bytes, engine)
    except Exception as e:
        st.error(f"Oxuma zamanı xəta: {e}")
        st.stop()
    d = rep["decision"]
    st.markdown(f"<div class='decision {d}'><h2>{DECISION_ICON[d]} {rep['decision_az']}</h2>"
                f"<p>Emal vaxtı: {rep['seconds']:.2f} san · Mühərrik: {rep['engine']}</p></div>",
                unsafe_allow_html=True)
    if source_name and "_" in source_name and source_name.split("_")[0] in RECEIPT_CREDIT:
        st.caption(f"Mənbə: açıq məlumat dəsti {RECEIPT_CREDIT[source_name.split('_')[0]]} "
                   "(şəxsi məlumatlar dəstin müəllifləri tərəfindən bulanıqlaşdırılıb)")
    left, right = st.columns([1, 1.2])
    with left:
        st.image(cv2.cvtColor(rep["image"], cv2.COLOR_BGR2RGB), width="stretch")
    with right:
        ex = rep["extracted"]
        labels = {"merchant": "Satıcı", "date": "Tarix", "address": "Ünvan", "total": "Yekun məbləğ",
                  "currency": "Valyuta", "receipt_number": "Çek nömrəsi"}
        unsure = set(ex.get("uncertain_fields") or [])
        st.subheader("JSON nəticəsi")
        st.dataframe(pd.DataFrame([{"Sahə": v, "Dəyər": ex.get(k) or "—",
                                    "Etibarlılıq": "⚠️ şübhəli" if k in unsure else "✅"}
                                   for k, v in labels.items()]), hide_index=True, width="stretch")
        if ex.get("items"):
            st.markdown("**Mallar / xidmətlər:**")
            st.dataframe(pd.DataFrame(ex["items"]).rename(columns={"name": "Ad", "qty": "Say", "price": "Qiymət"}),
                         hide_index=True, width="stretch")
        st.subheader("Yoxlamalar")
        st.dataframe(pd.DataFrame([{"": STATUS_ICON[c["status"]], "Yoxlama": c["title"], "Nəticə": c["status"],
                                    "Təfərrüat": c["detail"]} for c in rep["checks"]]),
                     hide_index=True, width="stretch")
        with st.expander("Tam JSON"):
            st.json({k: v for k, v in ex.items() if k != "raw_text"})
        if ex.get("raw_text"):
            with st.expander("OCR mətni (xam)"):
                st.code(ex["raw_text"], language=None)


if is_receipt:
    render_receipt(image_bytes, engine, source_name)
    st.stop()

# ------------------------------------------------------------------ header
st.title("🪪 eKYC Demo: Şəxsiyyət vəsiqəsinin avtomatik yoxlanılması")
st.caption("Komanda 2 · Multimodal AI & Generative Models · "
           "Sənədin şəkli → keyfiyyət → OCR → JSON → MRZ yoxlaması → bank qaydaları → risk → qərar")

tab_check, tab_about = st.tabs(["🔍 Yoxlama", "ℹ️ Sistem necə işləyir"])

with tab_check:
    if not image_bytes:
        st.info("Soldakı paneldən nümunə sənəd seçin, şəkil yükləyin və ya kamera ilə çəkin.")
        st.stop()

    try:
        with st.spinner("Sənəd yoxlanılır..."):
            report = run(image_bytes, engine)
    except Exception as e:  # show the error in the UI instead of a stack trace
        st.error(f"Yoxlama zamanı xəta: {e}")
        st.stop()
    log_path = write_audit_log(report, source_name or "?")

    # --- decision banner
    d = report["decision"]
    st.markdown(
        f"<div class='decision {d}'><h2>{DECISION_ICON[d]} {report['decision_az']}</h2>"
        f"<p>Risk balı: <b>{report['risk_score']}</b> · "
        f"Emal vaxtı: {report['timings']['total']:.2f} san · Mühərrik: {report['engine']}</p></div>",
        unsafe_allow_html=True)
    if report["reasons"]:
        with st.container(border=True):
            st.markdown("**Səbəblər:**" if d != "APPROVED" else "**Qeydlər (kiçik xəbərdarlıqlar):**")
            for r in report["reasons"]:
                st.markdown(f"- {r}")

    m1, m2, m3, m4 = st.columns(4)
    n = {s: sum(c["status"] == s for c in report["checks"]) for s in ("PASS", "WARN", "FAIL")}
    m1.metric("Risk balı", report["risk_score"], help="0–20 təsdiq · 21–50 əlavə yoxlama · 50+ rədd")
    m2.metric("✅ Keçdi", n["PASS"])
    m3.metric("⚠️ Xəbərdarlıq", n["WARN"])
    m4.metric("❌ Uğursuz", n["FAIL"])

    st.divider()
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("1–2. Sənəd və emal")
        card_rgb = cv2.cvtColor(report["card_image"], cv2.COLOR_BGR2RGB)
        st.image(card_rgb, caption="Aşkarlanmış və normallaşdırılmış sənəd", width="stretch")
        q = report["quality"]
        qc1, qc2, qc3 = st.columns(3)
        qc1.metric("Kəskinlik", int(q["sharpness"]), help="Laplacian dispersiyası, ≥120 normal")
        qc2.metric("Parlaqlıq", int(q["brightness"]), help="70–235 normal")
        qc3.metric("Ölçü", f"{q['width']}×{q['height']}")
        if not report["document_found"]:
            st.caption("ℹ️ Ayrıca sənəd konturu tapılmadı: bütün şəkil sənəd kimi qəbul edildi.")

    with right:
        st.subheader("3. OCR nəticəsi (JSON)")
        ex = masked_extracted(report["extracted"], do_mask)
        unsure = set(ex.get("uncertain_fields", []))
        rows = [{"Sahə": FIELD_AZ[k], "Dəyər": ex.get(k) or "—",
                 "Etibarlılıq": "⚠️ şübhəli" if k in unsure else "✅"} for k in FIELD_AZ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if ex.get("mrz"):
            st.markdown("**MRZ (maşın oxunan zona):**")
            st.code("\n".join(ex["mrz"]), language=None)
        for note in report["extracted"].get("mrz_corrections") or []:
            st.caption(f"🔧 {note}")
        with st.expander("Tam JSON"):
            st.json({k: v for k, v in ex.items()})

    st.divider()
    st.subheader("4–7. Yoxlamalar və risk qiymətləndirilməsi")
    df = pd.DataFrame([{
        "": STATUS_ICON[c["status"]],
        "Yoxlama": c["title"],
        "Nəticə": c["status"],
        "Risk balı": str(c["points"]) if c["points"] else "",
        "Təfərrüat": c["detail"],
        "Hüquqi əsas": c.get("law", ""),
    } for c in report["checks"]])
    st.dataframe(df, hide_index=True, width="stretch")

    st.subheader("8. Yekun qərar")
    st.markdown(f"**{DECISION_ICON[d]} {report['decision_az']}** "
                f"(qayda: ❌ varsa → rədd; bal ≤ 20 → təsdiq; ≤ 50 → əlavə yoxlama; > 50 → rədd)")
    st.caption(f"⏱️ Emal: əvvəlcədən emal {report['timings']['preprocess']} san · "
               f"OCR {report['timings']['ocr']} san · qaydalar {report['timings']['rules']} san · "
               f"Audit jurnalı: {log_path.relative_to(ROOT)}")

with tab_about:
    st.markdown("""
### Sistem arxitekturası
| Mərhələ | Modul | Texnologiya |
|---|---|---|
| 1. Sənədin əldə edilməsi | Şəkil keyfiyyəti (bulanıqlıq, işıq, rəng, ölçü) | OpenCV: Laplacian dispersiyası |
| 2. Aşkarlanma və emal | Sənədin kənarları, perspektivin düzəldilməsi, kontrast | OpenCV: Canny, kontur, CLAHE |
| 3. OCR → JSON | Sahələrin oxunması | **Claude** (vizual dil modeli) və ya **Tesseract** (şablon zonaları) |
| 4. MRZ yoxlaması | ICAO 9303 yoxlama rəqəmləri (7-3-1 çəkiləri) | Python |
| 5. Uyğunluq | Çap olunmuş sahələr ↔ MRZ | Python |
| 6. Bank qaydaları | Tələb olunan sahələr, müddət, 18+ yaş, FİN və sənəd formatı, tarix məntiqi | Python (MB 04/2, MB 44/5) |
| 7. Risk balı | Xəbərdarlıqların balları cəmlənir | Qayda mühərriki |
| 8. Qərar | Təsdiq / Əlavə yoxlama / Rədd + səbəblər | Qayda mühərriki |

### Qərar qaydaları
- **Ciddi pozuntu** (səhv MRZ yoxlama rəqəmi, çap ↔ MRZ uyğunsuzluğu, müddəti bitmiş sənəd, 18 yaşdan kiçik, yanlış FİN formatı) → **Rədd edildi**
- Pozuntu yoxdursa, risk balı: **0–20 → Təsdiqləndi**, **21–50 → Əlavə yoxlama**, **50+ → Rədd edildi**
- **Şəkil keyfiyyəti zəifdirsa** saxtakarlıq qərarı verilmir: müştəridən yenidən şəkil istənilir (Əlavə yoxlama)

### Hüquqi əsas (Azərbaycan)
| Qayda | Mənbə |
|---|---|
| Müştəri uyğunluğu tədbirləri hesab açılmazdan **əvvəl**; tamamlanmadıqda hesab açılmır | ƏL/TMM Qanunu, 4.2.1 və 4.14 |
| Məlumatlar **etibarlı, müstəqil mənbə** əsasında yoxlanılır | ƏL/TMM Qanunu, 4.4.1 |
| Tələb olunan məlumatlar: ad, soyad, ata adı, doğum tarixi, cins, FİN / sənəd nömrəsi | MB 04/2, Əlavə 1 |
| Təhrif olunmuş və ya ziddiyyətli məlumat → hesab açılmasından imtina | MB 04/2, 7.1.1 |
| Sənədin etibarlılığına şübhə → uğursuz eyniləşdirmə | MB 04/2, video eyniləşdirmə tələbləri 7.2.7 |
| Fəaliyyət qabiliyyətinin yoxlanılması (18+), azyaşlı üçün yalnız qanuni nümayəndə | MB 44/5, 4.5 və 3.2 |
| Şəkil **rəngli**, keyfiyyətli olmalıdır | MB 44/5, 5.5.1–5.5.3 |
| Qeydlər ən azı **5 il** saxlanılır | ƏL/TMM Qanunu, 6.2 |

Ətraflı: `docs/regulations.md`. MB 44/5 – Mərkəzi Bankın "Məsafədən hesabların açılması Qaydası" (16.12.2025);
MB 04/2 – "Bank hesablarının açılması, aparılması və bağlanması Qaydası" (04.02.2022).

### Qəbz oxuma
Qəbzlər üçün açıq məlumat dəstləri istifadə olunur: **SROIE 2019** (skan edilmiş mağaza qəbzləri) və
**CORD v2** (telefonla çəkilmiş qəbzlər), hər ikisi CC BY 4.0. Sistem satıcını, tarixi, ünvanı, yekun məbləği
JSON-a çevirir və əsas yoxlamaları aparır (məbləğ müsbətdir, tarix gələcəkdə deyil, malların cəmi ↔ yekun).

### Məhdudiyyətlər
- Holoqram, mikroşrift kimi fiziki təhlükəsizlik elementləri adi fotoşəkildən yoxlanıla bilməz.
- Rəsmi dövlət məlumat bazası ilə yoxlama demo üçün mümkün deyil.
- Tesseract-ın yalnız ingilis dili modeli quraşdırılıb: **ə, ş, ğ** hərfləri səhv oxuna bilər (ad yoxlaması buna görə yumşaqdır).
- Bütün nümunələr saxtadır (sintetik) və real şəxslərə aid deyil.
""")
