"""
Tanıma motoru: MediaPipe + MLP + yumuşatma (oylama) + kelime oluşturma.
Arayüz (Tkinter) bunu kullanır; çizim işi burada yok.
"""
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.utils.landmarks import extract_features

MODEL_PATH = BASE_DIR / "models" / "sign_mlp.pt"

CONF_THRESHOLD = 0.70   # bu olasılığın altındaki tahmin oya girmez
WINDOW = 10             # son kaç kare oylanır
MIN_VOTES = 6           # harfin gösterilmesi için gereken oy
HOLD_SEC = 1.0          # harf bu kadar sabit kalırsa metne eklenir
DETECT_CONF = 0.5       # MediaPipe el algılama eşiği


class Smoother:
    """Güven eşiği + oylama ile harfi kararlı hale getirir, metni biriktirir."""

    def __init__(self, classes, conf_threshold=CONF_THRESHOLD, window=WINDOW,
                 min_votes=MIN_VOTES, hold_sec=HOLD_SEC):
        self.classes = classes
        self.conf_threshold = conf_threshold
        self.min_votes = min_votes
        self.hold_sec = hold_sec
        self.history = deque(maxlen=window)
        self.text = ""
        self._stable_letter = None
        self._stable_since = 0.0
        self._last_added = None

    # --- metin işlemleri
    def add_space(self):
        self.text += " "

    def backspace(self):
        self.text = self.text[:-1]

    def clear(self):
        self.text = ""

    # --- her kare
    def hand_lost(self, now):
        self.history.clear()
        self._last_added = None          # aynı harf el çekilince tekrar yazılabilir
        self._track_hold(None, now)

    def update(self, idx, conf, now):
        """Kare tahminini işler; kararlı harfi (str) ya da None döner."""
        self.history.append(idx if conf >= self.conf_threshold else -1)
        top, votes = Counter(self.history).most_common(1)[0]
        letter = self.classes[top] if (top != -1 and votes >= self.min_votes) else None
        self._track_hold(letter, now)
        return letter

    def _track_hold(self, letter, now):
        if letter is not None and letter == self._stable_letter:
            if now - self._stable_since >= self.hold_sec and self._last_added != letter:
                self.text += letter
                self._last_added = letter
        else:
            self._stable_letter, self._stable_since = letter, now

    def hold_progress(self, now):
        """0..1: harfin metne eklenmesine ne kadar kaldı (arayüz çubuğu için)."""
        if self._stable_letter is None or self._last_added == self._stable_letter:
            return 0.0
        return min(1.0, (now - self._stable_since) / self.hold_sec)


@dataclass
class Result:
    has_hand: bool = False
    n_hands: int = 0
    hand_labels: list = field(default_factory=list)
    letter: str = None            # kararlı harf (None = emin değil)
    conf: float = 0.0             # anlık tahminin olasılığı
    top3: list = field(default_factory=list)   # [(harf, olasılık), ...]
    hold: float = 0.0


class Recognizer:
    def __init__(self, model_path=MODEL_PATH, detect_conf=DETECT_CONF):
        import torch
        import mediapipe as mp
        from src.utils.model import SignMLP

        self.torch = torch
        ckpt = torch.load(model_path, map_location="cpu")
        self.classes = ckpt["classes"]
        self.model = SignMLP(in_dim=ckpt["in_dim"], n_classes=len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.mp_hands = mp.solutions.hands
        self.drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(max_num_hands=2,
                                         min_detection_confidence=detect_conf,
                                         min_tracking_confidence=detect_conf)
        self.smoother = Smoother(self.classes)

    def process(self, frame_bgr, draw=True):
        """
        frame_bgr: AYNALANMIŞ (cv2.flip) kare - veri toplamayla aynı olmalı.
        draw=True ise el iskeleti kare üzerine çizilir.
        """
        import cv2
        torch = self.torch

        results = self.hands.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        features = extract_features(results)
        now = time.time()

        if features is None:
            self.smoother.hand_lost(now)
            return Result()

        if draw:
            for hl in results.multi_hand_landmarks:
                self.drawing.draw_landmarks(frame_bgr, hl,
                                            self.mp_hands.HAND_CONNECTIONS)

        with torch.no_grad():
            probs = torch.softmax(
                self.model(torch.from_numpy(features).unsqueeze(0)), dim=1)[0]
        tp, ti = torch.topk(probs, k=min(3, len(self.classes)))
        top3 = [(self.classes[i], p) for p, i in zip(tp.tolist(), ti.tolist())]

        letter = self.smoother.update(ti[0].item(), tp[0].item(), now)
        labels = [h.classification[0].label for h in results.multi_handedness]

        return Result(has_hand=True, n_hands=len(labels), hand_labels=labels,
                      letter=letter, conf=tp[0].item(), top3=top3,
                      hold=self.smoother.hold_progress(now))

    def close(self):
        self.hands.close()