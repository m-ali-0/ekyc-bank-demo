# Legal basis of the checks (Azerbaijan)

Every rule in `kyc/rules.py` cites the clause it implements. This file explains which
document each rule comes from and what the system **cannot** do.

> ⚠️ These are a student project's readings of the legal texts, not legal advice. Check the
> current wording at [e-qanun.az](https://e-qanun.az) before you rely on it.

## Sources

| Short name | Document | Where it was read |
|---|---|---|
| **ƏL/TMM Qanunu** | "Cinayət yolu ilə əldə edilmiş əmlakın leqallaşdırılmasına və terrorçuluğun maliyyələşdirilməsinə qarşı mübarizə haqqında" Law of the Republic of Azerbaijan (2022, published 31.01.2023) | [president.az/az/articles/view/58762](https://president.az/az/articles/view/58762) |
| **MB 04/2** | CBAR Board Decision No. 04/2 of 04.02.2022: "Bank hesablarının açılması, aparılması və bağlanması Qaydası" (with later amendments) | [uploads.cbar.az](https://uploads.cbar.az/assets/fbc1fc9dcdd6bc8424af2f984.pdf) |
| **MB 44/5** | CBAR Board Decision No. 44/5 of 16.12.2025: "Məsafədən hesabların açılması Qaydası" | [uploads.cbar.az](https://uploads.cbar.az/assets/2948b6cc26f5d3ad0e96e23d2.pdf) |
| ICAO Doc 9303 | International standard for machine readable travel documents (MRZ check digits) | technical standard |

## What the law requires, and how the app implements it

| Requirement (clause) | What the text says (short) | Rule in the app |
|---|---|---|
| **ƏL/TMM 4.2.1** | Customer due diligence must be done before a business relationship (e.g. an account) is opened | The whole pipeline runs before the "account" is opened |
| **ƏL/TMM 4.4.1** | Identify the customer and verify the data against "reliable, independent sources" | MRZ check digits; printed text ↔ MRZ (two independent readings) |
| **ƏL/TMM 4.14** | If due diligence cannot be completed: no transaction, no relationship, **no account**, and the case is reported | Any FAIL → **Rejected**; reason shown |
| **ƏL/TMM 6.2** | Identification records are kept **for at least 5 years** | The audit log (`logs/audit_log.jsonl`) stores the decision, without personal data |
| **MB 04/2, Annex 1, items 2–5** | Required data: first name, surname, patronymic, date and place of birth, sex, citizenship, FİN (if none: the document's series and number) | `required_fields` check; `fin_format`, `doc_format` |
| **MB 04/2, Annex 2, Note 2** | Identity document for citizens of Azerbaijan: **şəxsiyyət vəsiqəsi** (ID card) | The app checks the ID card |
| **MB 04/2, 7.1.1** | Refuse to open the account if documents are incomplete, or the data is **"qeyri-dürüst, təhrif olunmuş və ya ziddiyyətli"** (false, distorted or contradictory) | Printed ↔ MRZ mismatch, wrong check digit, illogical dates → **Rejected** |
| **MB 04/2, 7.2** | The customer can ask for the reason of a refusal | Every decision lists its reasons with their legal basis |
| **MB 04/2, video-ID requirements 7.2.3** | Video identification fails if poor light or low image quality makes a visual check impossible | Blurred, dark or grey photo → **Needs review**, customer asked for a new photo |
| **MB 04/2, video-ID requirements 7.2.7** | Video identification fails if there is doubt about the document's validity or the person's legal capacity | Expired document → **Rejected** |
| **MB 44/5, 4.5** | Check the customer's legal capacity (**fəaliyyət qabiliyyəti**) | Under 18 → no full capacity → **Rejected** for self-service opening |
| **MB 44/5, 3.2** | A remote account for a natural person can only be opened through their legal representative (parent, adoptive parent, guardian), not through other representatives | The rejection message points the customer to their legal representative |
| **MB 44/5, 5.5.2–5.5.3** | The image must be **in colour**; the face must be clearly visible, without shadow or covering | `quality` check: grey copy → **Needs review** |

## What is **not** covered (out of scope for the demo)

| Requirement | Why it isn't in the demo |
|---|---|
| **MB 44/5, 5.7**: liveness check with at least 3 random movements | Needs a live camera session; possible next step |
| **MB 44/5, 5.8** and video-ID 5.1/5.3: compare the face with the photo in the **state information system** and on the document | No access to the state database; face matching not built yet |
| **MB 04/2, 4.3** / **MB 44/5, 4.3.3**: fetch data from state information systems | No access to the state systems (IAMAS etc.) |
| **MB 04/2, 7.1.2**: refuse if the person is on the **sanctions list** | Not requested for this project version |
| Physical security features (holograms, microprint), video-ID 5.1 | Can't be checked reliably from a photo |
| Date/place of birth, citizenship, address (Annex 1) | Not all of these are on our sample card; in practice they come from the application form |

## Notes on assumptions
- **Age 18:** MB 44/5 4.5 requires checking legal capacity, which in Azerbaijani law is full from age 18.
  We could not read the exact Civil Code article online, so the rule is: **under 18 → no self-service opening**.
- **FİN format** (7 letters/digits) and **document number format** (`AA` + 7 digits, `AZE` + 8 digits) are
  based on the format of documents in use. We couldn't find an official source online (e-qanun.az and
  the EU PRADO register were not reachable for automated reading).
