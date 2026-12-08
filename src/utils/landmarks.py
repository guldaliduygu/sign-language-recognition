"""
Veri toplama, eğitim ve canlı tanıma için ORTAK özellik çıkarımı.
Normalizasyon tek yerde durur; üç dosyada kopya olursa biri bozulduğunda
model sessizce yanlış tahmin etmeye başlar.

Özellik vektörü (126 sayı): [sol el 21x3] + [sağ el 21x3]
Her el: bileğe göre göreceli, en büyük |x|,|y| değerine bölünmüş.
Bu, mevcut landmarks.csv ile birebir aynı formattır.
"""
from functools import lru_cache

import numpy as np

# TİD alfabesi (29 harf). Veri toplamada bu sırayla gezilir.
ALPHABET = list("ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZ")
N_FEATURES = 126


def csv_columns():
    cols = ["label"]
    for hand_num in range(2):
        for i in range(21):
            cols += [f"hand{hand_num}_x{i}",
                     f"hand{hand_num}_y{i}",
                     f"hand{hand_num}_z{i}"]
    return cols


def normalize_hand(hand_landmarks):
    pts = np.array([[p.x, p.y, p.z] for p in hand_landmarks.landmark],
                   dtype=np.float32)
    pts = pts - pts[0]                       # bilek = orijin
    scale = np.max(np.abs(pts[:, :2]))
    if scale > 0:
        pts = pts / scale
    return pts


def extract_features(results):
    """MediaPipe sonucundan 126'lık vektör üretir; el yoksa None döner."""
    if not results.multi_hand_landmarks:
        return None

    hands = {}
    for lm, handed in zip(results.multi_hand_landmarks,
                          results.multi_handedness):
        hands[handed.classification[0].label] = normalize_hand(lm)

    zero = np.zeros((21, 3), dtype=np.float32)
    left = hands.get("Left", zero)
    right = hands.get("Right", zero)
    return np.concatenate([left, right]).flatten()


# ---------------------------------------------------------------- yazı
# cv2.putText Türkçe karakterleri (Ç, Ğ, İ, Ö, Ş, Ü) çizemez; PIL kullanıyoruz.
_FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
]


@lru_cache(maxsize=None)
def _get_font(size):
    from PIL import ImageFont
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()   # Türkçe harfler eksik görünebilir


def draw_texts(frame_bgr, items):
    """
    items: [(metin, (x, y), boyut, (r, g, b)), ...]
    Tek PIL dönüşümüyle hepsini çizer ve yeni BGR kare döner.
    """
    from PIL import Image, ImageDraw
    img = Image.fromarray(frame_bgr[:, :, ::-1])
    draw = ImageDraw.Draw(img)
    for text, xy, size, color in items:
        draw.text(xy, text, font=_get_font(size), fill=color)
    return np.array(img)[:, :, ::-1].copy()