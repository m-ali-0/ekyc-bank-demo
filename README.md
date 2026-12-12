# eKYC Demo: automatic ID document checks for banks (Team 2)

**Topic:** "Bank Sektorunda Şəxsiyyət və Sənədlərin Avtomatik Yoxlanılması"
(Multimodal AI & Generative Models)

A web app that reads an ID card from a photo, turns it into **JSON**, runs **bank rule checks**
based on Azerbaijani law and Central Bank (CBAR) rules, and decides: ✅ **Approved** / ⚠️ **Needs review** /
❌ **Rejected**, with the reasons and the legal clause behind each one.
It also reads **receipts / payment slips** into JSON (tested on two open datasets).

## Running it

```bash
cd ekyc-bank-demo
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
brew install tesseract              # classic OCR engine (if not installed already)
.venv/bin/python data/generate_ids.py   # 29 fake sample cards
.venv/bin/python data/receipt_data.py   # 20+20 sample receipts from the open datasets (see below)
.venv/bin/streamlit run app.py          # opens http://localhost:8501
```

**Claude engine (optional):** run `ant auth login`, or set `ANTHROPIC_API_KEY`. The app then shows
"Claude (vision language model)" as a second OCR engine. Without it, the app runs fully offline with Tesseract.

## Deploying on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and choose **Create app → Deploy a public app from GitHub**.
2. Repository: this repo, branch `main`, main file `app.py`. Under **Advanced settings**, pick Python **3.12**.
3. `packages.txt` installs Tesseract on the server, and `requirements.txt` installs the Python packages.
4. Optional, Claude engine: add `ANTHROPIC_API_KEY = "..."` under **Settings → Secrets**.

The cloud server runs Linux with a different Tesseract build, so accuracy can differ slightly from the numbers below.

## Pipeline (follows the 8 stages in the report)

| # | Stage | File | Method |
|---|---|---|---|
| 1 | Image quality | `kyc/preprocess.py` | Blur (Laplacian variance), brightness, resolution |
| 2 | Detection and processing | `kyc/preprocess.py` | Canny edges, contour, perspective correction, CLAHE |
| 3 | OCR → JSON | `kyc/ocr.py` | **Tesseract** (template zones) or **Claude** (vision LLM, JSON schema) |
| 4 | MRZ check | `kyc/mrz.py` | ICAO 9303 check digits (7-3-1), correcting OCR errors with the check digits |
| 5 | Consistency | `kyc/rules.py` | Printed fields ↔ MRZ (birth date, expiry date, document no., FİN, name) |
| 6 | Bank rules | `kyc/rules.py` | Required fields, expired, 18+ age, FİN/document format, date order, colour image. Each cites its legal clause |
| 7 | Risk score | `kyc/rules.py` | Warning points are added up |
| 8 | Decision | `kyc/rules.py` | Any FAIL → reject · ≤20 → approve · ≤50 → review · >50 → reject |

### Decision principles
- **A bad photo is not evidence of fraud:** if quality is poor, the case goes to *review* and the customer is asked for a new photo.
- **Fail closed:** if the birth or expiry date can't be cross-checked, the system does not approve automatically.
- **Two independent readings:** the printed fields and the MRZ are compared. A small difference in letter/digit fields (O vs 0) counts as OCR doubt; any difference in a date is treated as forgery.
- **Privacy:** all samples are synthetic and marked "NÜMUNƏ / SPECIMEN". The audit log (`logs/audit_log.jsonl`) stores no personal data, and personal fields can be masked in the UI.

## Legal basis (Azerbaijan)

Every check in `kyc/rules.py` names the clause it implements; the app shows it in the "Hüquqi əsas" column.
The full mapping, and what is **not** covered, is in [`docs/regulations.md`](docs/regulations.md). Sources:

- **AML/CFT law** (ƏL/TMM Qanunu, 2022): Art. 4.2.1 (due diligence before an account), 4.4.1 (verify against
  reliable, independent sources), 4.14 (no account if due diligence can't be completed), 6.2 (keep records 5 years)
- **CBAR 04/2** (04.02.2022), "Bank hesablarının açılması, aparılması və bağlanması Qaydası": Annex 1 (required
  data: name, surname, patronymic, birth date, sex, FİN), 7.1.1 (refuse if data is false, distorted or contradictory)
- **CBAR 44/5** (16.12.2025), "Məsafədən hesabların açılması Qaydası": 4.5 (legal capacity → 18+), 3.2 (minors
  only through a legal representative), 5.5 (image quality, **colour** image)

A grey photocopy is now flagged (CBAR 44/5, 5.5.2) and sent to review: new test scenario `grayscale_copy`.

## Evaluation (`evaluate.py`)

The rules were developed on the `data/samples` set (28 cards) and on two intermediate test sets.
The final numbers come from **116 cards (seed 9999) that the system never saw during development**:

```bash
.venv/bin/python data/generate_ids.py --seed 9999 --scale 4 --out data/final_eval
.venv/bin/python evaluate.py            # → results/tesseract/
```

| Metric | Result (Tesseract) |
|---|---|
| Decision accuracy | **93.1%** (108/116) |
| Fraud detection rate | **100%** (48/48 invalid/forged cards rejected) |
| FAR: forged card approved | **0%** |
| FRR: genuine card not approved | 15.4% (8/52: 4 to review, 4 rejected) |
| MRZ read exactly (clear photos) | 92% |
| Average processing time | ~1.5 s / document |

Field accuracy (exact match): dates 96–100%, document no. 93%, FİN 77%. Names:

| Name field | Letters right (ə→a, ş→s ignored) before → **after MRZ correction** | Exact, with ə/ş/ü |
|---|---|---|
| Surname | 10% → **100%** | 10% → 17% |
| First name | 50% → **100%** | 44% → 44% |

Exact matches stay low because only Tesseract's English model is installed: it can't read **ə, ş, ğ, ü**, and the
MRZ writes them as plain letters. The name check is lenient for the same reason.
Charts: `results/tesseract/ocr_field_accuracy.png`, `results/tesseract/decision_confusion.png`.

### Problems we found during development (good material for the slides)
1. **MRZ font:** Courier gave poor results. Moving to Andale Mono, which is closer to the OCR-B font real MRZs use, improved it a lot.
2. **OCR confusions** (0↔O, 1↔I↔T, 4↔L, <↔K): fixed with position rules and check digits, plus several readings of the same line and "voting" between them.
3. **The composite check digit is weak (mod 10):** a wrong FİN reading can pass it by chance about 1 in 10 times, so it is cross-checked against the printed FİN.
4. **Security gap:** in one test, the printed birth date wasn't read, so a **forged card was approved**. Fix: the "fail closed" rule.
5. **Names misread** ("Hüseynov" → "Museynoy"): H/M and v/y look alike in small print, names have no check digit, and
   the English OCR model can't read ə/ş/ü. Fix: the printed name is corrected letter by letter from MRZ line 3,
   which is read with an A–Z whitelist in a clearer font (`kyc/mrz.py: correct_name`). The MRZ writes ə/ş/ü as A/S/U,
   so letters that were read correctly keep their Azerbaijani form. The name **check** still compares the raw
   printed reading with the MRZ, so the correction can't hide a tampered name. Compare with
   `python evaluate.py --no-name-fix`.
6. **False rejects:** most of the 8 genuine cards that weren't approved come from FİN reading errors. A stronger OCR model (Claude) should reduce this. It can be measured with `python evaluate.py --engine claude`.

## Receipts (`kyc/receipt.py`, `evaluate_receipts.py`)

Receipts come from two **open datasets**, both CC BY 4.0, with personal data already blurred by their authors:

| Dataset | What it is | Used |
|---|---|---|
| [SROIE 2019](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) (ICDAR) | Scanned store receipts, labels: company, date, address, total | test split, 361 receipts |
| [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (NAVER Clova) | Phone photos of restaurant receipts, labels: items, total | test split, 100 receipts |

The parquet files go in `data/receipts/sroie/test.parquet` and `data/receipts/cord/test.parquet` (425 MB in total,
not in git). Receipt → JSON: merchant, date, address, total, currency, items, receipt number. Basic checks: total
found and positive, date not in the future, sum of items ≈ total (Claude engine only).

```bash
.venv/bin/python evaluate_receipts.py --n 100    # → results/receipts_tesseract/
```

| Field (Tesseract, 100 receipts each) | SROIE | CORD |
|---|---|---|
| Total | 59% | 35% |
| Date | 79% | (no label) |
| Merchant (≥80% similar) | 64% | (blurred) |
| Address (≥80% similar) | 61% | (blurred) |
| Average time | 1.0 s | 0.7 s |

Classic OCR plus text rules has a clear ceiling here, especially on phone photos (CORD). Receipts are where a vision
language model (the Claude engine) should help most; it can be measured with `--engine claude`.

## Limitations
- Physical security features such as holograms and microprint can't be checked from a photo.
- There is no check against an official government database (not possible for a demo).
- Face matching (selfie ↔ document photo) and liveness detection are not built yet (possible next step).
- The cards are synthetic and use a single template; real photos (glare, angle, other document types) would lower accuracy.
  No official AZ ID specimen could be downloaded (the EU PRADO register blocks automated access).
- Not covered from the CBAR rules: liveness check (44/5, 5.7), face match against the state database (44/5, 5.8),
  sanctions list (04/2, 7.1.2).
- The receipt reader can say "read" while a value is wrong (e.g. SROIE: 74 marked read, but 59 totals correct):
  a person still has to confirm amounts.
