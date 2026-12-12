"""Stages 1-2: image quality check and document detection (Computer Vision, OpenCV)."""
from __future__ import annotations

import cv2
import numpy as np

CARD_W, CARD_H = 1000, 630  # ID-1 card ratio (85.6 x 54 mm)

# thresholds (tuned on the synthetic samples; see evaluate.py)
MIN_SHARPNESS = 120.0      # variance of Laplacian
MIN_BRIGHTNESS = 70.0      # mean grey level 0-255
MAX_BRIGHTNESS = 235.0
MIN_WIDTH = 600


def decode(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Şəkil oxunmadı (dəstəklənməyən format).")
    return img


def quality(img: np.ndarray) -> dict:
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(grey, cv2.CV_64F).var())
    bright = float(grey.mean())
    h, w = grey.shape
    issues = []
    if sharp < MIN_SHARPNESS:
        issues.append(f"Şəkil bulanıqdır (kəskinlik {sharp:.0f} < {MIN_SHARPNESS:.0f})")
    if bright < MIN_BRIGHTNESS:
        issues.append(f"Şəkil çox qaranlıqdır (parlaqlıq {bright:.0f} < {MIN_BRIGHTNESS:.0f})")
    if bright > MAX_BRIGHTNESS:
        issues.append(f"Şəkil çox işıqlıdır (parlaqlıq {bright:.0f})")
    # CBAR 44/5, 5.5.2: the image must be in colour (a grey copy/print of a document is suspicious)
    b, g, r = (img[..., i].astype(np.int16) for i in range(3))
    colourfulness = float((abs(r - g) + abs(g - b)).mean())
    if colourfulness < 3.0:
        issues.append(f"Şəkil rəngli deyil (MB 44/5, 5.5.2 tələb edir), rənglilik {colourfulness:.1f}")
    if w < MIN_WIDTH:
        issues.append(f"Çözünürlük aşağıdır ({w}px < {MIN_WIDTH}px)")
    return {"sharpness": round(sharp, 1), "brightness": round(bright, 1), "colourfulness": round(colourfulness, 1),
            "width": w, "height": h, "ok": not issues, "issues": issues}


def _order(pts: np.ndarray) -> np.ndarray:
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def detect_document(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Find the card in a photo and correct perspective. Returns (card, found)."""
    h, w = img.shape[:2]
    grey = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(grey, 50, 150), None, iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(c)
        if area < 0.2 * w * h or area > 0.98 * w * h:
            continue  # too small, or the whole image is already the card
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4:
            src = _order(approx.reshape(4, 2).astype(np.float32))
            dst = np.array([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]], dtype=np.float32)
            m = cv2.getPerspectiveTransform(src, dst)
            return cv2.warpPerspective(img, m, (CARD_W, CARD_H)), True
    # no separate card outline: treat the whole image as the card
    return cv2.resize(img, (CARD_W, int(CARD_W * h / w))), False


def enhance_for_ocr(img: np.ndarray) -> np.ndarray:
    """Grey + contrast normalisation (CLAHE) so dark photos still read."""
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return clahe.apply(grey)
