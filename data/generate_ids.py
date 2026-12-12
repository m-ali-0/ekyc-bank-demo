"""Generate synthetic (fake) ID cards with ground truth, for testing the eKYC demo.

Every card is clearly marked "NÜMUNƏ / SPECIMEN" and uses invented people,
so no real personal data is ever used.

Run:  python data/generate_ids.py                                  (development set)
      python data/generate_ids.py --seed 2026 --scale 2 --out data/test   (unseen test set)
Out:  <out>/samples/*.png  +  <out>/ground_truth/*.json
"""
from __future__ import annotations

import json
import random
import string
import sys
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from kyc.mrz import build_td1  # noqa: E402


FONT_TEXT = "/Library/Fonts/Arial Unicode.ttf"
FONT_MRZ = "/System/Library/Fonts/Supplemental/Andale Mono.ttf"  # closest system font to OCR-B

MALE = ["Əli", "Rəşad", "Elvin", "Tural", "Orxan", "Kənan", "Şahin", "Fərid", "Nicat", "Murad"]
FEMALE = ["Nərmin", "Aysel", "Günay", "Ləman", "Səbinə", "Nigar", "Fidan", "Şəhla", "Aytən", "Lalə"]
SURNAMES = ["Məmmədov", "Əliyev", "Hüseynov", "Quliyev", "Həsənov", "İsmayılov", "Rəhimov", "Səfərov", "Novruzov", "Cəfərov"]
FATHERS = ["Araz", "Zamin", "Elmir", "Rəşad", "Nadir", "Famil", "Mayis", "Zahir", "Elnur", "Faiq"]

TODAY = date.today()
W, H = 1000, 630

# scenario -> (count, expected decision)
SCENARIOS = {
    "valid": (12, "APPROVED"),
    "expiring_soon": (1, "APPROVED"),
    "expired": (3, "REJECTED"),
    "underage": (2, "REJECTED"),
    "tampered_birth_date": (3, "REJECTED"),
    "bad_mrz_checksum": (2, "REJECTED"),
    "bad_fin_format": (2, "REJECTED"),
    "blurry": (2, "REVIEW"),
    "dark": (1, "REVIEW"),
    "grayscale_copy": (1, "REVIEW"),  # CBAR 44/5, 5.5.2: image must be in colour
}


def font(size: int, mrz: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_MRZ if mrz else FONT_TEXT, size)


def rand_fin(rng: random.Random) -> str:
    alphabet = string.ascii_uppercase.replace("I", "").replace("O", "") + string.digits
    return "".join(rng.choice(alphabet) for _ in range(7))


def make_person(rng: random.Random, scenario: str) -> dict:
    sex = rng.choice("MF")
    given = rng.choice(MALE if sex == "M" else FEMALE)
    surname = rng.choice(SURNAMES)
    if sex == "F":
        surname = surname + "a"  # Məmmədov -> Məmmədova
    age_years = rng.randint(19, 70) if scenario != "underage" else rng.randint(15, 17)
    birth = TODAY - timedelta(days=age_years * 365 + rng.randint(10, 300))
    issue = TODAY - timedelta(days=rng.randint(200, 3000))
    expiry = issue + timedelta(days=365 * 10)
    if scenario == "expired":
        expiry = TODAY - timedelta(days=rng.randint(30, 900))
        issue = expiry - timedelta(days=365 * 10)
    elif scenario == "expiring_soon":
        expiry = TODAY + timedelta(days=rng.randint(5, 25))
        issue = expiry - timedelta(days=365 * 10)
    return {
        "surname": surname,
        "given_name": given,
        "father_name": rng.choice(FATHERS),
        "sex": sex,
        "birth_date": birth,
        "issue_date": issue,
        "expiry_date": expiry,
        "document_number": "AA" + "".join(rng.choice(string.digits) for _ in range(7)),
        "fin": rand_fin(rng),
    }


def draw_avatar(img: Image.Image, box: tuple[int, int, int, int], rng: random.Random) -> None:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    av = Image.new("RGB", (w, h), (214, 222, 232))
    d = ImageDraw.Draw(av)
    cx = w // 2
    tone = rng.choice([(233, 196, 160), (210, 165, 125), (190, 140, 100), (245, 214, 186)])
    d.ellipse([cx - w * 0.42, h * 0.66, cx + w * 0.42, h * 1.4], fill=(60, 70, 90))
    d.ellipse([cx - w * 0.22, h * 0.18, cx + w * 0.22, h * 0.62], fill=tone)
    d.chord([cx - w * 0.24, h * 0.13, cx + w * 0.24, h * 0.45], 180, 360,
            fill=rng.choice([(40, 30, 25), (80, 55, 35), (20, 20, 20)]))
    d.rectangle([0, 0, w - 1, h - 1], outline=(120, 130, 145), width=2)
    img.paste(av, (x0, y0))


def render(p: dict, mrz_lines: list[str], printed_birth: date, printed_fin: str, rng: random.Random) -> Image.Image:
    img = Image.new("RGB", (W, H), (238, 242, 247))
    d = ImageDraw.Draw(img)
    # soft background pattern
    for i in range(-H, W, 22):
        d.line([(i, 0), (i + H, H)], fill=(228, 234, 242), width=6)
    d.rectangle([0, 0, W, 70], fill=(30, 64, 110))
    d.text((24, 16), "NÜMUNƏ ŞƏXSİYYƏT VƏSİQƏSİ", font=font(30), fill="white")
    d.text((W - 300, 24), "TƏDRİS ÜÇÜN / FOR TRAINING", font=font(18), fill=(200, 215, 235))

    draw_avatar(img, (30, 95, 260, 420), rng)

    fields = [
        ("Soyadı / Surname", p["surname"]),
        ("Adı / Given name", p["given_name"]),
        ("Atasının adı / Patronymic", p["father_name"]),
        ("Doğum tarixi / Date of birth", printed_birth.strftime("%d.%m.%Y")),
        ("Cinsi / Sex", "K / M" if p["sex"] == "M" else "Q / F"),
        ("Sənədin nömrəsi / Document No", p["document_number"]),
        ("FİN", printed_fin),
        ("Verilmə tarixi / Issued", p["issue_date"].strftime("%d.%m.%Y")),
        ("Etibarlıdır / Expiry", p["expiry_date"].strftime("%d.%m.%Y")),
    ]
    x, y = 290, 88
    col2_x = 650
    for i, (label, value) in enumerate(fields):
        cx = x if i < 5 else col2_x
        cy = y + (i if i < 5 else i - 5) * 60
        d.text((cx, cy), label, font=font(15), fill=(95, 105, 120))
        d.text((cx, cy + 19), value, font=font(27), fill=(15, 20, 30))

    # MRZ band
    d.rectangle([0, H - 175, W, H], fill=(250, 250, 250))
    for i, line in enumerate(mrz_lines):
        d.text((60, H - 160 + i * 50), line, font=font(40, mrz=True), fill=(10, 10, 10))

    # watermark
    wm = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    wd = ImageDraw.Draw(wm)
    wd.text((150, 260), "NÜMUNƏ • SPECIMEN", font=font(64), fill=(200, 40, 40, 45))
    wm = wm.rotate(18, center=(W / 2, H / 2))
    img = Image.alpha_composite(img.convert("RGBA"), wm).convert("RGB")
    return img


def degrade(img: Image.Image, scenario: str) -> Image.Image:
    if scenario == "blurry":
        return img.filter(ImageFilter.GaussianBlur(3.2))
    if scenario == "dark":
        return ImageEnhance.Brightness(img).enhance(0.32)
    if scenario == "grayscale_copy":
        return img.convert("L").convert("RGB")
    return img


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=570, help="random seed (use another one for a test set)")
    ap.add_argument("--out", type=Path, default=ROOT, help="folder that gets samples/ and ground_truth/")
    ap.add_argument("--scale", type=int, default=1, help="multiply the number of cards per scenario")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    samples, truth_dir = args.out / "samples", args.out / "ground_truth"
    samples.mkdir(parents=True, exist_ok=True)
    truth_dir.mkdir(parents=True, exist_ok=True)
    for f in list(samples.glob("*.png")) + list(truth_dir.glob("*.json")):
        f.unlink()

    n = 0
    for scenario, (count, expected) in SCENARIOS.items():
        for _ in range(count * args.scale):
            n += 1
            p = make_person(rng, scenario)
            mrz_fin = p["fin"]
            printed_fin = p["fin"]
            if scenario == "bad_fin_format":
                printed_fin = mrz_fin = p["fin"][:5] + "-"  # 6 chars, illegal symbol
            mrz = build_td1(p["document_number"], mrz_fin, p["birth_date"], p["sex"],
                            p["expiry_date"], p["surname"], p["given_name"])
            printed_birth = p["birth_date"]
            if scenario == "tampered_birth_date":
                # someone edited the printed date to look older; MRZ still has the original
                printed_birth = p["birth_date"] - timedelta(days=365 * rng.randint(3, 8))
            if scenario == "bad_mrz_checksum":
                l2 = mrz[1]
                bad = str((int(l2[6]) + rng.randint(1, 9)) % 10)
                mrz[1] = l2[:6] + bad + l2[7:]

            img = degrade(render(p, mrz, printed_birth, printed_fin, rng), scenario)
            sid = f"id_{n:02d}_{scenario}"
            img.save(samples / f"{sid}.png")

            truth = {
                "id": sid,
                "scenario": scenario,
                "expected_decision": expected,
                "fields": {
                    "surname": p["surname"],
                    "given_name": p["given_name"],
                    "father_name": p["father_name"],
                    "birth_date": printed_birth.isoformat(),
                    "sex": p["sex"],
                    "document_number": p["document_number"],
                    "fin": printed_fin,
                    "issue_date": p["issue_date"].isoformat(),
                    "expiry_date": p["expiry_date"].isoformat(),
                    "mrz": mrz,
                },
            }
            (truth_dir / f"{sid}.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2))
    print(f"Generated {n} synthetic ID cards in {samples}")


if __name__ == "__main__":
    main()
