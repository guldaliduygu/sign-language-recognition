"""
Kelime tanıma motoru: MediaPipe Holistic + otomatik işaret bölütleme + GRU.

İşaretin başı/sonu otomatik bulunur:
    eller kalkar (bilek omuz hizasının ACTIVE_Y altından yukarı çıkar) -> kayıt başlar
    eller iner / kaybolur (END_FRAMES kare boyunca)                   -> kayıt biter,
    kaydedilen dizi modele verilir.
Arayüz (ve kendi veri toplama aracımız) bunu kullanır.
"""
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.utils.holistic import (create_holistic, extract_raw, frame_active,
                                prepare)

WORD_MODEL_PATH = BASE_DIR / "models" / "word_gru.pt"

WORD_CONF = 0.55      # bu olasılığın altındaki kelime metne eklenmez
START_FRAMES = 3      # kaç kare üst üste aktif olunca kayıt başlar
END_FRAMES = 8        # kaç kare üst üste pasif olunca kayıt biter (~0.3 sn)
MIN_FRAMES = 10       # bundan kısa hareketler yok sayılır
MAX_FRAMES = 150      # en uzun kayıt (~5 sn)
PRE_FRAMES = 4        # kayıt başlamadan önceki kareler de eklenir


class Segmenter:
    """Kare kare ham veri alır; bir işaret bittiğinde (T, 48, 3) dizi döner."""

    def __init__(self, start_frames=START_FRAMES, end_frames=END_FRAMES,
                 min_frames=MIN_FRAMES, max_frames=MAX_FRAMES, pre_frames=PRE_FRAMES):
        self.start_frames, self.end_frames = start_frames, end_frames
        self.min_frames, self.max_frames = min_frames, max_frames
        self.pre = deque(maxlen=pre_frames + start_frames)
        self.reset()

    def reset(self):
        self.pre.clear()
        self.frames = []
        self.recording = False
        self.active_run = 0
        self.inactive_run = 0

    def push(self, raw):
        active = frame_active(raw)
        if not self.recording:
            self.pre.append(raw)
            self.active_run = self.active_run + 1 if active else 0
            if self.active_run >= self.start_frames:
                self.recording = True
                self.frames = list(self.pre)
                self.inactive_run = 0
            return None

        self.frames.append(raw)
        self.inactive_run = 0 if active else self.inactive_run + 1
        if self.inactive_run >= self.end_frames or len(self.frames) >= self.max_frames:
            seq = np.stack(self.frames)
            self.reset()
            # sondaki pasif kareler zaten prepare() içinde kırpılır
            if len(seq) - self.end_frames >= self.min_frames:
                return seq
        return None


@dataclass
class WordResult:
    has_body: bool = False
    n_hands: int = 0
    active: bool = False          # bu karede el kalkık mı
    recording: bool = False       # şu an işaret kaydediliyor mu
    rec_frames: int = 0
    word: str = None              # bu karede tanınıp metne EKLENEN kelime
    rejected: bool = False        # işaret bitti ama güven düşük
    conf: float = 0.0             # son tahminin olasılığı
    top3: list = field(default_factory=list)   # son tahmin [(kelime, olasılık)]


class WordRecognizer:
    def __init__(self, model_path=WORD_MODEL_PATH, conf_threshold=WORD_CONF,
                 detect_conf=0.5):
        import torch
        import mediapipe as mp
        from src.utils.word_model import SignGRU

        self.torch = torch
        ckpt = torch.load(model_path, map_location="cpu")
        self.keys = ckpt["classes"]
        self.labels = ckpt["labels"]
        self.seq_len = ckpt["seq_len"]
        self.model = SignGRU(in_dim=ckpt["in_dim"], n_classes=len(self.keys),
                             **ckpt.get("model_args", {}))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.conf_threshold = conf_threshold
        self.mp = mp
        self.drawing = mp.solutions.drawing_utils
        self.holistic = create_holistic(detect_conf=detect_conf)
        self.segmenter = Segmenter()
        self.words = []               # tanınan kelimeler (cümle)
        self.last_top3 = []
        self.last_conf = 0.0

    # --- cümle işlemleri
    def backspace(self):
        if self.words:
            self.words.pop()

    def clear(self):
        self.words.clear()

    @property
    def text(self):
        return " ".join(self.words)

    # --- tahmin
    def predict(self, seq):
        """Ham dizi -> [(etiket, olasılık), ...] en olası 3 kelime."""
        torch = self.torch
        x = torch.from_numpy(prepare(seq, self.seq_len)).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1)[0]
        tp, ti = torch.topk(probs, k=min(3, len(self.keys)))
        return [(self.labels[i], p) for p, i in zip(tp.tolist(), ti.tolist())]

    def process(self, frame_bgr, draw=True):
        """
        frame_bgr: AYNALANMAMIŞ kamera karesi. Ekranda göstermek için
        çizimden SONRA cv2.flip ile çevirin.
        """
        import cv2
        res = self.holistic.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        raw = extract_raw(res)
        if draw:
            self._draw(frame_bgr, res)

        seq = self.segmenter.push(raw)
        out = WordResult(
            has_body=res.pose_landmarks is not None,
            n_hands=int(res.left_hand_landmarks is not None)
            + int(res.right_hand_landmarks is not None),
            active=frame_active(raw),
            recording=self.segmenter.recording,
            rec_frames=len(self.segmenter.frames))

        if seq is not None:
            top3 = self.predict(seq)
            self.last_top3, self.last_conf = top3, top3[0][1]
            if top3[0][1] >= self.conf_threshold:
                self.words.append(top3[0][0])
                out.word = top3[0][0]
            else:
                out.rejected = True
        out.top3, out.conf = self.last_top3, self.last_conf
        return out

    def _draw(self, frame, res):
        h = self.mp.solutions.holistic
        styles = self.mp.solutions.drawing_styles
        if res.pose_landmarks:
            self.drawing.draw_landmarks(
                frame, res.pose_landmarks, h.POSE_CONNECTIONS,
                landmark_drawing_spec=styles.get_default_pose_landmarks_style())
        for hand in (res.left_hand_landmarks, res.right_hand_landmarks):
            if hand:
                self.drawing.draw_landmarks(frame, hand, h.HAND_CONNECTIONS)

    def close(self):
        self.holistic.close()
