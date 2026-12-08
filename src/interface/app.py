"""
Türk İşaret Dili Tanıma - masaüstü arayüzü (Tkinter).

Çalıştırma:  python main.py app

Kullanım: Harfi kameraya göster, ~1 sn sabit tut -> metne eklenir.
Klavye:   BOŞLUK = boşluk ekle | BACKSPACE = sil | ESC = çıkış
"""
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import cv2
from PIL import Image, ImageTk

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.recognition.engine import Recognizer, MODEL_PATH, CONF_THRESHOLD

CAMERA_INDEX = 0
VIDEO_W, VIDEO_H = 640, 480
PLACEHOLDER = "Harfi göster ve ~1 sn sabit tut..."

# renkler
BG, PANEL, CARD = "#0f1219", "#181d2a", "#252c3f"
TEXT, MUTED = "#e8ebf2", "#8a93a8"
GREEN, AMBER, RED, BLUE = "#4ade80", "#fbbf24", "#f87171", "#60a5fa"

FONT = "Segoe UI"


class App:
    def __init__(self, root):
        self.root = root
        root.title("Türk İşaret Dili Tanıma")
        root.configure(bg=BG)
        root.resizable(False, False)

        self.rec = Recognizer()
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.show_landmarks = tk.BooleanVar(value=True)

        self._build_ui()
        root.bind("<space>", lambda e: self.add_space())
        root.bind("<BackSpace>", lambda e: self.backspace())
        root.bind("<Escape>", lambda e: self.close())
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.update_frame()

    # ------------------------------------------------------------ arayüz
    def _build_ui(self):
        # başlık
        head = tk.Frame(self.root, bg=BG)
        head.grid(row=0, column=0, columnspan=2, sticky="w", padx=20, pady=(16, 8))
        tk.Label(head, text="Türk İşaret Dili Tanıma", bg=BG, fg=TEXT,
                 font=(FONT, 20, "bold")).pack(anchor="w")
        tk.Label(head, text="Gerçek zamanlı harf tanıma  ·  MediaPipe + PyTorch",
                 bg=BG, fg=MUTED, font=(FONT, 10)).pack(anchor="w")

        # sol: kamera
        left = tk.Frame(self.root, bg=PANEL, padx=8, pady=8)
        left.grid(row=1, column=0, padx=(20, 10), pady=(0, 20), sticky="n")
        self.video = tk.Label(left, bg="black", width=VIDEO_W, height=VIDEO_H)
        self.video.pack()

        # sağ: sonuç paneli
        right = tk.Frame(self.root, bg=PANEL, padx=20, pady=14)
        right.grid(row=1, column=1, padx=(10, 20), pady=(0, 20), sticky="ns")

        self._caption(right, "TANINAN HARF")
        self.letter_lbl = tk.Label(right, text="–", bg=PANEL, fg=MUTED,
                                   font=(FONT, 84, "bold"))
        self.letter_lbl.pack(pady=(0, 0))

        self.conf_bar = tk.Canvas(right, width=290, height=10, bg=PANEL,
                                  highlightthickness=0)
        self.conf_bar.pack()
        self.conf_lbl = tk.Label(right, text="güven: –", bg=PANEL, fg=MUTED,
                                 font=(FONT, 10))
        self.conf_lbl.pack(anchor="w", pady=(2, 0))
        self.status_lbl = tk.Label(right, text="El bekleniyor...", bg=PANEL,
                                   fg=MUTED, font=(FONT, 10))
        self.status_lbl.pack(anchor="w")
        self.alt_lbl = tk.Label(right, text="", bg=PANEL, fg=MUTED,
                                font=(FONT, 9))
        self.alt_lbl.pack(anchor="w")

        self._caption(right, "METNE EKLENİYOR", pady=(12, 2))
        self.hold_bar = tk.Canvas(right, width=290, height=6, bg=PANEL,
                                  highlightthickness=0)
        self.hold_bar.pack()

        self._caption(right, "METİN", pady=(14, 2))
        self.text_lbl = tk.Label(right, text=PLACEHOLDER, bg=CARD, fg=MUTED,
                                 font=(FONT, 18), wraplength=270, justify="left",
                                 anchor="nw", padx=10, pady=8, height=3)
        self.text_lbl.pack(fill="x")

        btns = tk.Frame(right, bg=PANEL)
        btns.pack(fill="x", pady=(10, 0))
        for label, cmd in (("Boşluk", self.add_space), ("Sil ⌫", self.backspace),
                           ("Temizle", self.clear), ("Kopyala", self.copy)):
            tk.Button(btns, text=label, command=cmd, bg=CARD, fg=TEXT,
                      activebackground=BLUE, activeforeground="black",
                      relief="flat", bd=0, highlightthickness=0, padx=8, pady=6, takefocus=0,
                      font=(FONT, 10)).pack(side="left", expand=True,
                                            fill="x", padx=2)

        tk.Checkbutton(right, text="El iskeletini göster",
                       variable=self.show_landmarks, bg=PANEL, fg=MUTED,
                       selectcolor=CARD, activebackground=PANEL,
                       activeforeground=TEXT, takefocus=0, highlightthickness=0,
                       font=(FONT, 9)).pack(anchor="w", pady=(10, 0))

    def _caption(self, parent, text, pady=(0, 0)):
        tk.Label(parent, text=text, bg=PANEL, fg=MUTED,
                 font=(FONT, 8, "bold")).pack(anchor="w", pady=pady)

    @staticmethod
    def _draw_bar(canvas, frac, color):
        w, h = int(canvas["width"]), int(canvas["height"])
        canvas.delete("all")
        canvas.create_rectangle(0, 0, w, h, fill=CARD, width=0)
        if frac > 0:
            canvas.create_rectangle(0, 0, w * min(frac, 1.0), h,
                                    fill=color, width=0)

    # ------------------------------------------------------------ eylemler
    def add_space(self):
        self.rec.smoother.add_space()

    def backspace(self):
        self.rec.smoother.backspace()

    def clear(self):
        self.rec.smoother.clear()

    def copy(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.rec.smoother.text)

    def close(self):
        self.cap.release()
        self.rec.close()
        self.root.destroy()

    # ------------------------------------------------------------ döngü
    def update_frame(self):
        ok, frame = self.cap.read()
        if ok:
            frame = cv2.flip(frame, 1)   # veri toplamayla AYNI olmalı
            res = self.rec.process(frame, draw=self.show_landmarks.get())
            self._show_video(frame)
            self._show_state(res)
        self.root.after(15, self.update_frame)

    def _show_video(self, frame):
        h, w = frame.shape[:2]
        scale = min(VIDEO_W / w, VIDEO_H / h)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.video.configure(image=img, width=img.width(), height=img.height())
        self.video.image = img   # referansı tut, yoksa görüntü kaybolur

    def _show_state(self, res):
        if not res.has_hand:
            self.letter_lbl.config(text="–", fg=MUTED)
            self.status_lbl.config(text="El bekleniyor...", fg=MUTED)
            self.conf_lbl.config(text="güven: –")
            self.alt_lbl.config(text="")
            self._draw_bar(self.conf_bar, 0, MUTED)
            self._draw_bar(self.hold_bar, 0, GREEN)
        else:
            if res.letter is None:
                self.letter_lbl.config(text="?", fg=AMBER)
                self.status_lbl.config(
                    text=f"{res.n_hands} el algılandı · emin değilim", fg=AMBER)
            else:
                self.letter_lbl.config(text=res.letter, fg=GREEN)
                self.status_lbl.config(
                    text=f"{res.n_hands} el algılandı", fg=MUTED)

            bar_color = GREEN if res.conf >= CONF_THRESHOLD else RED
            self._draw_bar(self.conf_bar, res.conf, bar_color)
            self.conf_lbl.config(text=f"güven: {res.conf:.0%}")
            alts = "  ·  ".join(f"{l} {p:.0%}" for l, p in res.top3[1:])
            self.alt_lbl.config(text=f"diğer olasılıklar: {alts}")
            self._draw_bar(self.hold_bar, res.hold, GREEN)

        text = self.rec.smoother.text
        if text:
            self.text_lbl.config(text=text, fg=TEXT)
        else:
            self.text_lbl.config(text=PLACEHOLDER, fg=MUTED)


def main():
    root = tk.Tk()
    if not MODEL_PATH.exists():
        messagebox.showerror("Model bulunamadı",
                             f"{MODEL_PATH}\n\nÖnce modeli eğitin:\npy main.py train")
        root.destroy()
        return
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()