"""
Arayüzün arka plan işçisi: kamera + MediaPipe + model.
Ayrı iş parçacığında (QThread) çalışır, böylece arayüz donmaz.
"""
import sys
import time
from pathlib import Path

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.recognition.engine import CONF_THRESHOLD, HOLD_SEC
from src.recognition.word_engine import WORD_CONF

LETTER, WORD = "letter", "word"


class Worker(QThread):
    """Kamera + MediaPipe + model. Arayüz donmasın diye ayrı iş parçacığında."""
    frame_ready = Signal(QImage)
    state = Signal(dict)
    appended = Signal(str, str, float)      # tür (letter/word), değer, olasılık
    error = Signal(str)

    def __init__(self, source=0):
        super().__init__()
        self.source = source
        self.mode = LETTER
        self.draw = True
        self.letter_conf = CONF_THRESHOLD
        self.word_conf = WORD_CONF
        self.letter_hold = HOLD_SEC
        self._running = True
        self._reopen = False
        self._reset = False
        self._recs = {}

    # --- arayüzden çağrılır
    def set_camera(self, index):
        self.source = index
        self._reopen = True

    def set_mode(self, mode):
        self.mode = mode
        self._reset = True

    def stop(self):
        self._running = False
        self.wait(3000)

    # --- iş parçacığı içi
    def _recognizer(self, mode):
        if mode not in self._recs:
            if mode == LETTER:
                from src.recognition.engine import Recognizer
                self._recs[mode] = Recognizer()
            else:
                from src.recognition.word_engine import WordRecognizer
                self._recs[mode] = WordRecognizer()
        return self._recs[mode]

    def _open(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.error.emit(f"Kamera açılamadı: {self.source}")
            return None
        return cap

    def run(self):
        cap = self._open()
        t_prev, fps = time.time(), 0.0
        while self._running:
            if isinstance(self.source, str) and cap is not None:   # video dosyası: gerçek hız
                wait = 1 / (cap.get(cv2.CAP_PROP_FPS) or 30) - (time.time() - t_prev)
                if wait > 0:
                    self.msleep(int(wait * 1000))
            if self._reopen:
                self._reopen = False
                if cap:
                    cap.release()
                cap = self._open()
            if cap is None:
                self.msleep(200)
                continue
            ok, frame = cap.read()
            if not ok:
                if isinstance(self.source, str):          # video bitti: başa sar
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.msleep(30)
                continue

            mode = self.mode
            try:
                rec = self._recognizer(mode)
            except Exception as e:                        # model yok / bozuk
                self.error.emit(f"Model yüklenemedi ({mode}): {e}")
                self.mode = LETTER if mode == WORD else mode
                self.msleep(500)
                continue
            if self._reset:
                self._reset = False
                if mode == LETTER:
                    rec.smoother.history.clear()
                    rec.smoother.text = ""
                else:
                    rec.segmenter.reset()

            st = self._process_letter(rec, frame) if mode == LETTER \
                else self._process_word(rec, frame)
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
            t_prev = now
            st["fps"] = fps
            self.state.emit(st)

            view = st.pop("_view")
            rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self.frame_ready.emit(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())

        if cap:
            cap.release()
        for rec in self._recs.values():
            rec.close()

    def _process_letter(self, rec, frame):
        rec.smoother.conf_threshold = self.letter_conf
        rec.smoother.hold_sec = self.letter_hold
        frame = cv2.flip(frame, 1)                 # harf modeli aynalı kareyle eğitildi
        r = rec.process(frame, draw=self.draw)
        if rec.smoother.text:                      # Smoother yeni harf ekledi
            self.appended.emit(LETTER, rec.smoother.text, r.conf)
            rec.smoother.text = ""
        return {"mode": LETTER, "_view": frame, "detected": r.has_hand,
                "detail": f"{r.n_hands} el" if r.has_hand else "El bekleniyor",
                "main": r.letter, "conf": r.conf if r.has_hand else 0.0,
                "top3": r.top3 if r.has_hand else [], "progress": r.hold,
                "threshold": self.letter_conf}

    def _process_word(self, rec, frame):
        rec.conf_threshold = self.word_conf
        r = rec.process(frame, draw=self.draw)     # kelime modeli AYNASIZ kareyle çalışır
        view = cv2.flip(frame, 1)
        if r.word:
            self.appended.emit(WORD, r.word, r.conf)
        if not r.has_body:
            detail = "Vücut görünmüyor, biraz geri çekilin"
        elif r.recording:
            detail = f"İşaret kaydediliyor ({r.rec_frames} kare)"
        else:
            detail = f"Hazır, {r.n_hands} el" if r.n_hands else "Hazır, elleri kaldırın"
        return {"mode": WORD, "_view": view, "detected": r.has_body, "detail": detail,
                "recording": r.recording, "rec_frames": r.rec_frames,
                "word": r.word, "rejected": r.rejected, "conf": r.conf,
                "top3": r.top3, "threshold": self.word_conf}
