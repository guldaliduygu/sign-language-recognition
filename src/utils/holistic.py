"""
Kelime (hareketli işaret) tanıma için ORTAK özellik çıkarımı.
AUTSL çıkarımı, kendi veri toplamamız, eğitim ve canlı tanıma hepsi bunu kullanır.

Ham kare = (48, 3) dizi, görüntü koordinatlarında (x, y, z); eksik nokta = NaN
    0..5    vücut: sol/sağ omuz, sol/sağ dirsek, sol/sağ bilek
    6..26   işaretçinin SOL eli (21 nokta)
    27..47  işaretçinin SAĞ eli (21 nokta)
"Sol/sağ" her zaman işaretçinin kendi sol/sağıdır; eller, hangi vücut bileğine
yakın olduklarına göre atanır (fix_handedness). Böylece MediaPipe'ın el etiketi
kuralı (aynalı/aynasız) ne olursa olsun AUTSL CSV'leri ve canlı kamera tutarlı kalır.
Yüz noktaları kullanılmaz: elimizdeki AUTSL MediaPipe verisinde yok.

ÖNEMLİ: Kelime modunda kare AYNALANMADAN işlenir (AUTSL videoları aynalı değil).
Sadece ekranda gösterirken çevrilir. Harf modu ise aynalı kareyle çalışır.
"""
import numpy as np

# MediaPipe Pose indeksleri: 11/12 omuzlar, 13/14 dirsekler, 15/16 bilekler
POSE_IDX = (11, 12, 13, 14, 15, 16)
N_POSE = len(POSE_IDX)
N_HAND = 21
N_POINTS = N_POSE + 2 * N_HAND                      # 48
L_SHOULDER, R_SHOULDER = POSE_IDX.index(11), POSE_IDX.index(12)
L_WRIST_POSE, R_WRIST_POSE = POSE_IDX.index(15), POSE_IDX.index(16)
LH = slice(N_POSE, N_POSE + N_HAND)
RH = slice(N_POSE + N_HAND, N_POINTS)
LH_WRIST, RH_WRIST = N_POSE, N_POSE + N_HAND

SEQ_LEN = 32          # model girişi: her işaret bu kadar kareye yeniden örneklenir
FEATURE_DIM = N_POINTS * 2 + 2 * N_HAND * 3 + 2      # 96 + 126 + 2 = 224

# Bilek, omuz çizgisinin en fazla bu kadar "omuz genişliği" altındaysa el
# "işaret yapıyor" sayılır. Eller aşağıda / kucakta dururken işaret yok demektir.
ACTIVE_Y = 1.0

# Omuzlar görünmüyorsa kullanılacak varsayılan çerçeve
_DEFAULT_CENTER = np.array([0.5, 0.5], dtype=np.float32)
_DEFAULT_SCALE = 0.3


# ------------------------------------------------------------ çıkarım
def extract_raw(results):
    """MediaPipe Holistic sonucundan (48, 3) ham kare üretir."""
    raw = np.full((N_POINTS, 3), np.nan, dtype=np.float32)
    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark
        raw[:N_POSE] = [[lm[i].x, lm[i].y, lm[i].z] for i in POSE_IDX]
    if results.left_hand_landmarks:
        raw[LH] = [[p.x, p.y, p.z] for p in results.left_hand_landmarks.landmark]
    if results.right_hand_landmarks:
        raw[RH] = [[p.x, p.y, p.z] for p in results.right_hand_landmarks.landmark]
    return fix_handedness(raw[None])[0]


def fix_handedness(seq):
    """
    (T, 48, 3): her karede elleri, bilekleri vücudun sol/sağ bileğine
    hangi atama daha yakınsa ona göre yerleştirir.
    """
    seq = seq.copy()
    pl, pr = seq[:, L_WRIST_POSE, :2], seq[:, R_WRIST_POSE, :2]
    lw, rw = seq[:, LH_WRIST, :2], seq[:, RH_WRIST, :2]

    def d(a, b):
        return np.nan_to_num(np.linalg.norm(a - b, axis=1), nan=0.0)

    keep = d(lw, pl) + d(rw, pr)
    swap = d(lw, pr) + d(rw, pl)
    pose_ok = ~(np.isnan(pl[:, 0]) | np.isnan(pr[:, 0]))
    flip = pose_ok & (swap < keep)
    if flip.any():
        left = seq[flip, LH].copy()
        seq[flip, LH] = seq[flip, RH]
        seq[flip, RH] = left
    return seq


def create_holistic(static=False, complexity=1, detect_conf=0.5):
    import mediapipe as mp
    return mp.solutions.holistic.Holistic(
        static_image_mode=static, model_complexity=complexity,
        min_detection_confidence=detect_conf, min_tracking_confidence=detect_conf)


# ------------------------------------------------------------ vücut çerçevesi
def _frame_from_shoulders(ls, rs):
    """Omuz noktalarından (merkez, ölçek); geçersizse None."""
    if np.isnan(ls[0]) or np.isnan(rs[0]):
        return None
    scale = float(np.linalg.norm(ls[:2] - rs[:2]))
    if scale < 1e-4:
        return None
    return (ls[:2] + rs[:2]) / 2, scale


def body_frame(seq):
    """Dizinin tamamı için kararlı (merkez, ölçek): omuzların medyanı."""
    ls, rs = seq[:, L_SHOULDER, :2], seq[:, R_SHOULDER, :2]
    ok = ~(np.isnan(ls[:, 0]) | np.isnan(rs[:, 0]))
    if ok.any():
        center = np.median((ls[ok] + rs[ok]) / 2, axis=0)
        scale = float(np.median(np.linalg.norm(ls[ok] - rs[ok], axis=1)))
        if scale > 1e-4:
            return center.astype(np.float32), scale
    return _DEFAULT_CENTER, _DEFAULT_SCALE


def frame_active(raw, frame=None):
    """Bu karede en az bir el 'işaret yapıyor' mu?"""
    if frame is None:
        frame = _frame_from_shoulders(raw[L_SHOULDER], raw[R_SHOULDER])
    for w in (LH_WRIST, RH_WRIST):
        if np.isnan(raw[w, 0]):
            continue
        if frame is None:                 # omuz yok: görünen el aktif sayılır
            return True
        center, scale = frame
        if (raw[w, 1] - center[1]) / scale < ACTIVE_Y:
            return True
    return False


def active_mask(seq):
    frame = body_frame(seq)
    return np.array([frame_active(f, frame) for f in seq], dtype=bool)


def trim_active(seq, pad=2):
    """Baştaki/sondaki 'eller aşağıda' karelerini atar. Aktif kare yoksa None."""
    idx = np.flatnonzero(active_mask(seq))
    if idx.size == 0:
        return None
    return seq[max(0, idx[0] - pad): idx[-1] + pad + 1]


# ------------------------------------------------------------ özellikler
def _hand_shape(pts):
    """(T, 21, 3) -> bileğe göre, el boyuna bölünmüş şekil (T, 63)."""
    rel = pts - pts[:, :1]
    scale = np.nanmax(np.abs(rel[:, :, :2]), axis=(1, 2), initial=0.0)
    scale = np.where(scale > 0, scale, 1.0)[:, None, None]
    return np.nan_to_num(rel / scale).reshape(len(pts), -1)


def sequence_features(seq):
    """
    (T, 48, 3) ham dizi -> (T, 224) özellik:
      [96]  tüm noktaların vücuda göre x,y (omuz merkezi, omuz genişliği birimi)
      [126] iki elin şekli (bileğe göre, el boyuna bölünmüş, x,y,z)
      [2]   el görünüyor mu (sol, sağ)
    """
    seq = np.asarray(seq, dtype=np.float32)
    center, scale = body_frame(seq)
    with np.errstate(invalid="ignore"):
        body = np.nan_to_num((seq[:, :, :2] - center) / scale).reshape(len(seq), -1)
        shapes = [_hand_shape(seq[:, LH]), _hand_shape(seq[:, RH])]
    present = np.stack([~np.isnan(seq[:, LH_WRIST, 0]),
                        ~np.isnan(seq[:, RH_WRIST, 0])], axis=1).astype(np.float32)
    return np.concatenate([body, *shapes, present], axis=1).astype(np.float32)


def resample(feats, length=SEQ_LEN):
    """Değişken uzunluklu diziyi doğrusal aradeğerlemeyle sabit uzunluğa getirir."""
    n = len(feats)
    if n == 1:
        return np.repeat(feats, length, axis=0)
    pos = np.linspace(0, n - 1, length)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (pos - lo)[:, None].astype(np.float32)
    return feats[lo] * (1 - w) + feats[hi] * w


def prepare(seq, length=SEQ_LEN):
    """Ham dizi -> model girişi (length, FEATURE_DIM). Eğitim ve tanımada aynı."""
    trimmed = trim_active(seq)
    if trimmed is not None:
        seq = trimmed
    return resample(sequence_features(seq), length)


# ------------------------------------------------------------ veri artırma
def augment(seq, rng):
    """Eğitim için ham diziye rastgele dönüşüm (NaN'lar korunur)."""
    seq = seq.copy()
    T = len(seq)

    # zaman: rastgele kırpma (%80-100) ve hız değişimi (resample bunu karşılar)
    keep = max(4, int(T * rng.uniform(0.8, 1.0)))
    start = rng.integers(0, T - keep + 1)
    seq = seq[start:start + keep]

    # uzay: merkez etrafında ölçek, döndürme, kaydırma
    center, scale = body_frame(seq)
    ang = np.deg2rad(rng.uniform(-10, 10))
    rot = np.array([[np.cos(ang), -np.sin(ang)],
                    [np.sin(ang), np.cos(ang)]], dtype=np.float32)
    s = rng.uniform(0.85, 1.15) * np.array([rng.uniform(0.95, 1.05), 1.0])
    shift = rng.uniform(-0.05, 0.05, size=2) * scale
    xy = (seq[:, :, :2] - center) @ rot.T * s + center + shift
    seq[:, :, :2] = xy.astype(np.float32)

    # algılama hataları: bazı karelerde bir el kaybolur
    for hand in (LH, RH):
        drop = rng.random(len(seq)) < 0.08
        seq[drop, hand] = np.nan
    return seq
