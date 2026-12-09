"""
Türk İşaret Dili Tanıma - masaüstü arayüzü (PySide6).

Çalıştırma:  python main.py app
             python main.py app --source video.mp4     (kamera yerine video dosyası)

Modlar:
    Harf    harfi göster, ~1 sn sabit tut -> metne eklenir
    Kelime  elleri kaldır, işareti yap, indir -> kelime metne eklenir

Klavye:
    1 / 2              harf / kelime modu
    BOŞLUK             boşluk ekle
    BACKSPACE          son karakteri sil      CTRL+BACKSPACE  son kelimeyi sil
    ENTER              metni seslendir        CTRL+C          metni kopyala
    CTRL+S             metni kaydet           F11             tam ekran aç / kapat
    ESC                tam ekrandan çık
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QImage, QKeySequence, QPainter, QPainterPath,
                           QPen, QPixmap, QShortcut)
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow, QProgressBar,
                               QPushButton, QSizePolicy, QSlider, QStackedWidget,
                               QStyle, QVBoxLayout, QWidget)

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.interface.worker import LETTER, WORD, Worker
from src.recognition.engine import CONF_THRESHOLD, HOLD_SEC, MODEL_PATH
from src.recognition.word_engine import WORD_CONF, WORD_MODEL_PATH

# ------------------------------------------------------------------ tema
BG, SURFACE, CARD, BORDER = "#0b0e14", "#121722", "#1a2130", "#263046"
TEXT, MUTED, FAINT = "#e8ebf2", "#8a93a8", "#4b5366"
GREEN, AMBER, RED, BLUE = "#4ade80", "#fbbf24", "#f87171", "#60a5fa"
ACCENT = "#7c9cff"

STYLE = f"""
* {{ font-family: 'Segoe UI'; }}
QMainWindow, QWidget#root {{ background: {BG}; }}
QWidget {{ color: {TEXT}; font-size: 10pt; }}
QLabel {{ background: transparent; }}
QFrame#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; }}
QFrame#caption {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 16px; }}
QLabel#cardTitle {{ color: {MUTED}; font-size: 8pt; font-weight: 700; letter-spacing: 1px; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#title {{ font-size: 15pt; font-weight: 700; }}
QLabel#logo {{ background: {ACCENT}; color: #0b1020; border-radius: 10px;
              font-size: 13pt; font-weight: 800; }}

QPushButton {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px;
               padding: 8px 14px; color: {TEXT}; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {BORDER}; }}
QPushButton:disabled {{ color: {FAINT}; }}
QPushButton#primary {{ background: {ACCENT}; color: #0b1020; border: none; font-weight: 700; }}
QPushButton#primary:hover {{ background: #95b0ff; }}
QPushButton#ghost {{ background: transparent; border: 1px solid transparent; color: {MUTED}; }}
QPushButton#ghost:hover {{ color: {TEXT}; border-color: {BORDER}; }}

QFrame#segment {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; }}
QPushButton#seg {{ background: transparent; border: none; border-radius: 9px;
                   padding: 7px 20px; color: {MUTED}; font-weight: 600; }}
QPushButton#seg:hover {{ color: {TEXT}; }}
QPushButton#seg:checked {{ background: {ACCENT}; color: #0b1020; }}
QPushButton#tab {{ background: transparent; border: none; border-bottom: 2px solid transparent;
                   border-radius: 0; padding: 8px 4px; color: {MUTED}; font-weight: 600; }}
QPushButton#tab:hover {{ color: {TEXT}; }}
QPushButton#tab:checked {{ color: {TEXT}; border-bottom-color: {ACCENT}; }}

QProgressBar {{ background: {CARD}; border: none; border-radius: 4px; max-height: 8px; }}
QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ padding: 8px 6px; border-bottom: 1px solid {CARD}; }}
QListWidget#dict::item {{ background: {CARD}; border: 1px solid transparent; border-radius: 10px;
                          margin: 3px; padding: 8px 10px; }}
QListWidget#dict::item:hover {{ border-color: {BORDER}; }}
QListWidget#dict::item:selected {{ background: {CARD}; color: {TEXT}; border-color: {ACCENT}; }}
QSlider::groove:horizontal {{ background: {CARD}; height: 6px; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 16px; margin: -5px 0; border-radius: 8px; }}
QComboBox {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px;
             padding: 5px 10px; min-width: 110px; }}
QComboBox QAbstractItemView {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER};
                               selection-background-color: {ACCENT}; selection-color: #0b1020; }}
QCheckBox {{ spacing: 8px; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
QToolTip {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; }}
"""


_TR_ORDER = {c: i for i, c in enumerate("abcçdefgğhıijklmnoöprsştuüvyz")}


def tr_key(text):
    """Türkçe alfabeye göre sıralama anahtarı (ç, ğ, ı, ö, ş, ü doğru yerde)."""
    low = text.replace("I", "ı").replace("İ", "i").lower()
    return [_TR_ORDER.get(c, 100 + ord(c)) for c in low]


def qc(hex_color, alpha=255):
    c = QColor(hex_color)
    c.setAlpha(alpha)
    return c


def card(title=None):
    frame = QFrame()
    frame.setObjectName("card")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(8)
    if title:
        t = QLabel(title.upper())
        t.setObjectName("cardTitle")
        lay.addWidget(t)
    return frame, lay


def bar(color=BLUE):
    b = QProgressBar()
    b.setRange(0, 1000)
    b.setTextVisible(False)
    set_bar(b, 0, color)
    return b


def set_bar(b, frac, color):
    b.setValue(int(max(0.0, min(1.0, frac)) * 1000))
    b.setStyleSheet(f"QProgressBar::chunk {{ background: {color}; border-radius: 4px; }}")


def button(text, fn, name=None, tip=None):
    b = QPushButton(text)
    if name:
        b.setObjectName(name)
    if tip:
        b.setToolTip(tip)
    b.setFocusPolicy(Qt.NoFocus)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(fn)
    return b


# ====================================================================== video
class VideoView(QWidget):
    """Kamera görüntüsü + üzerine çizilen durum bilgileri."""

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(480, 360)
        self.pix = None
        self.message = "Kamera ve model hazırlanıyor…"
        self.ov = {}
        self.toast_text, self.toast_sub, self.toast_t = "", "", 0.0

    def set_frame(self, img):
        self.pix = QPixmap.fromImage(img)
        self.update()

    def set_overlay(self, ov):
        self.ov = ov

    def toast(self, text, sub=""):
        self.toast_text, self.toast_sub, self.toast_t = text, sub, time.time()
        self.update()

    def _pill(self, p, x, y, text, dot=None, align_right=False):
        f = QFont("Segoe UI", 10, QFont.DemiBold)
        p.setFont(f)
        tw = p.fontMetrics().horizontalAdvance(text)
        w = tw + (40 if dot else 24)
        h = 32
        if align_right:
            x -= w
        r = QRectF(x, y, w, h)
        p.setPen(Qt.NoPen)
        p.setBrush(qc("#000000", 150))
        p.drawRoundedRect(r, h / 2, h / 2)
        tx = x + 12
        if dot:
            p.setBrush(qc(dot))
            p.drawEllipse(QPointF(x + 18, y + h / 2), 5, 5)
            tx = x + 30
        p.setPen(qc(TEXT))
        p.drawText(QRectF(tx, y, tw + 4, h), Qt.AlignVCenter | Qt.AlignLeft, text)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        full = QRectF(self.rect())
        p.setPen(Qt.NoPen)
        p.setBrush(qc(SURFACE))
        p.drawRoundedRect(full, 18, 18)

        if self.pix is None:
            p.setPen(qc(MUTED))
            p.setFont(QFont("Segoe UI", 12))
            p.drawText(full, Qt.AlignCenter, self.message)
            return

        # görüntüyü oranını koruyarak alana sığdır
        iw, ih = self.pix.width(), self.pix.height()
        s = min(full.width() / iw, full.height() / ih)
        w, h = iw * s, ih * s
        r = QRectF(full.x() + (full.width() - w) / 2, full.y() + (full.height() - h) / 2, w, h)
        clip = QPainterPath()
        clip.addRoundedRect(r, 18, 18)
        p.save()
        p.setClipPath(clip)
        p.drawPixmap(r, self.pix, QRectF(self.pix.rect()))
        p.restore()

        ov = self.ov
        if ov.get("recording"):
            pulse = 0.55 + 0.45 * abs(np.sin(time.time() * 4))
            p.setPen(QPen(qc(RED, int(255 * pulse)), 5))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r.adjusted(2.5, 2.5, -2.5, -2.5), 16, 16)

        m = 16
        if ov.get("status"):
            self._pill(p, r.x() + m, r.y() + m, ov["status"], dot=ov.get("status_color", MUTED))
        if ov.get("fps") is not None:
            self._pill(p, r.right() - m, r.y() + m, f"{ov['fps']:.0f} FPS", align_right=True)

        # sol alt rozet: anlık tahmin + halka (güven / bekleme / kayıt)
        badge = ov.get("badge")
        if badge:
            d = 112
            br = QRectF(r.x() + m, r.bottom() - m - d, d, d)
            p.setPen(Qt.NoPen)
            p.setBrush(qc("#000000", 160))
            p.drawEllipse(br)
            ring = QRectF(br.adjusted(6, 6, -6, -6))
            p.setPen(QPen(qc("#ffffff", 40), 6))
            p.drawEllipse(ring)
            frac = max(0.0, min(1.0, ov.get("ring", 0.0)))
            if frac > 0:
                pen = QPen(qc(ov.get("ring_color", GREEN)), 6)
                pen.setCapStyle(Qt.RoundCap)
                p.setPen(pen)
                p.drawArc(ring, 90 * 16, int(-frac * 360 * 16))
            size = 40 if len(badge) <= 2 else (18 if len(badge) <= 6 else 13)
            p.setFont(QFont("Segoe UI", size, QFont.Bold))
            p.setPen(qc(ov.get("badge_color", TEXT)))
            p.drawText(br, Qt.AlignCenter, badge)

        # orta: tanınan harf / kelime bildirimi (solarak kaybolur)
        age = time.time() - self.toast_t
        if self.toast_text and age < 1.6:
            a = 1.0 if age < 1.0 else 1 - (age - 1.0) / 0.6
            p.setFont(QFont("Segoe UI", 44, QFont.Bold))
            tw = p.fontMetrics().horizontalAdvance(self.toast_text)
            bw, bh = max(220, tw + 80), 130
            tr = QRectF(r.center().x() - bw / 2, r.bottom() - m - bh - 8, bw, bh)
            p.setPen(Qt.NoPen)
            p.setBrush(qc("#000000", int(190 * a)))
            p.drawRoundedRect(tr, 22, 22)
            p.setPen(qc(GREEN, int(255 * a)))
            p.drawText(tr.adjusted(0, 6, 0, -30), Qt.AlignCenter, self.toast_text)
            p.setFont(QFont("Segoe UI", 11))
            p.setPen(qc(MUTED, int(255 * a)))
            p.drawText(tr.adjusted(0, 0, 0, -14), Qt.AlignHCenter | Qt.AlignBottom, self.toast_sub)


# ====================================================================== sözlük önizleme
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9),
              (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE_EDGES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5)]      # omuzlar, kollar


class SkeletonView(QWidget):
    """AUTSL örneğinden bir kelime işaretinin iskelet animasyonu (aynalı gösterilir)."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(260)
        self.seq, self.i = None, 0
        self.title = ""
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

    def play(self, seq, title, fps=30):
        from src.utils.holistic import body_frame
        self.seq, self.i, self.title = seq, 0, title
        self.center, self.scale = body_frame(seq)
        self.timer.start(int(1000 / fps))
        self.update()

    def stop(self):
        self.timer.stop()

    def _tick(self):
        if self.seq is not None:
            self.i = (self.i + 1) % (len(self.seq) + 15)   # sonda kısa bekleme
            self.update()

    def paintEvent(self, _):
        from src.utils.holistic import LH, N_POSE, RH
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        p.setPen(Qt.NoPen)
        p.setBrush(qc(CARD))
        p.drawRoundedRect(r, 12, 12)
        if self.seq is None:
            p.setPen(qc(MUTED))
            p.drawText(r, Qt.AlignCenter | Qt.TextWordWrap,
                       "Bir kelimeye tıklayın:\nişaretin nasıl yapıldığı burada oynatılır")
            return
        frame = self.seq[min(self.i, len(self.seq) - 1)]
        unit = min(r.width() / 3.2, r.height() / 3.9)        # 1 omuz genişliği kaç piksel
        origin = QPointF(r.center().x(), r.y() + r.height() * 0.45)
        clip = QPainterPath()
        clip.addRoundedRect(r, 12, 12)
        p.setClipPath(clip)

        def pt(xyz):
            x = -(xyz[0] - self.center[0]) / self.scale     # aynalı: kullanıcı ayna gibi görür
            y = (xyz[1] - self.center[1]) / self.scale
            return QPointF(origin.x() + x * unit, origin.y() + y * unit)

        # baş (omuz merkezinin üstünde, yaklaşık konum) ve gövde
        p.setPen(QPen(qc(FAINT), 3))
        p.setBrush(qc(BORDER))
        p.drawEllipse(QPointF(origin.x(), origin.y() - 0.95 * unit), 0.32 * unit, 0.4 * unit)
        p.setBrush(Qt.NoBrush)
        p.drawLine(QPointF(origin.x(), origin.y() - 0.5 * unit), origin)

        def draw(points, edges, color, width):
            pen = QPen(qc(color), width)
            pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            for a, b in edges:
                if not (np.isnan(points[a][0]) or np.isnan(points[b][0])):
                    p.drawLine(pt(points[a]), pt(points[b]))

        draw(frame[:N_POSE], POSE_EDGES, MUTED, 4)
        draw(frame[LH], HAND_EDGES, ACCENT, 2.5)
        draw(frame[RH], HAND_EDGES, GREEN, 2.5)
        p.setPen(qc(TEXT))
        p.setFont(QFont("Segoe UI", 12, QFont.Bold))
        p.drawText(r.adjusted(12, 8, -12, -8), Qt.AlignTop | Qt.AlignLeft, self.title)


def preview_sequence(key):
    """Kelime için önizleme dizisi (yerelde AUTSL verisi varsa), yoksa None."""
    from src.utils.holistic import trim_active
    from src.utils.word_data import AUTSL_DIR
    folder = AUTSL_DIR / "train" / key
    files = sorted(folder.glob("*.npy")) if folder.exists() else []
    if not files:
        return None, 30
    full = [f for f in files if not f.name.startswith("mp_0_50")]   # tam kare hızlı olanı seç
    f = (full or files)[0]
    seq = np.load(f).astype(np.float32)
    seq = trim_active(seq, pad=4) if trim_active(seq) is not None else seq
    return seq, (30 if full else 10)


# ====================================================================== pencere
class MainWindow(QMainWindow):
    def __init__(self, source=0):
        super().__init__()
        self.setWindowTitle("Türk İşaret Dili Tanıma")
        self.text = ""
        self.mode = LETTER
        self.last_word = None
        self.word_available = WORD_MODEL_PATH.exists()
        self.letter_classes, self.word_items = self._load_vocab()
        self.tts = self._make_tts()

        self.worker = Worker(source)
        self._build()
        self._shortcuts()
        self.worker.frame_ready.connect(self.video.set_frame)
        self.worker.state.connect(self.on_state)
        self.worker.appended.connect(self.on_appended)
        self.worker.error.connect(self.on_error)
        self.set_mode(LETTER)
        self.worker.start()

    # ------------------------------------------------------------ veri
    def _load_vocab(self):
        import torch
        letters = torch.load(MODEL_PATH, map_location="cpu")["classes"]
        words = []
        if self.word_available:
            ck = torch.load(WORD_MODEL_PATH, map_location="cpu")
            words = list(zip(ck["classes"], ck["labels"]))
        return letters, words

    def _make_tts(self):
        try:
            from PySide6.QtCore import QLocale
            from PySide6.QtTextToSpeech import QTextToSpeech
            tts = QTextToSpeech(self)
            tr = [v for v in tts.availableVoices() if v.locale().language() == QLocale.Turkish]
            if tr:
                tts.setVoice(tr[0])
            else:
                tts.setLocale(QLocale(QLocale.Turkish, QLocale.Turkey))
            return tts
        except Exception:
            return None

    # ------------------------------------------------------------ kurulum
    def _build(self):
        root = QWidget()
        root.setObjectName("root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(22, 16, 22, 18)
        outer.setSpacing(14)
        outer.addLayout(self._build_topbar())

        body = QHBoxLayout()
        body.setSpacing(16)
        outer.addLayout(body, 1)

        center = QVBoxLayout()
        center.setSpacing(12)
        self.video = VideoView()
        center.addWidget(self.video, 1)
        center.addWidget(self._build_caption())
        body.addLayout(center, 1)
        body.addWidget(self._build_side())

        self.setCentralWidget(root)
        self.setStyleSheet(STYLE)
        self._render_text()

    def _build_topbar(self):
        top = QHBoxLayout()
        top.setSpacing(12)
        logo = QLabel("TİD")
        logo.setObjectName("logo")
        logo.setFixedSize(46, 40)
        logo.setAlignment(Qt.AlignCenter)
        top.addWidget(logo)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        t = QLabel("Türk İşaret Dili Tanıma")
        t.setObjectName("title")
        self.subtitle = QLabel()
        self.subtitle.setObjectName("muted")
        titles.addWidget(t)
        titles.addWidget(self.subtitle)
        top.addLayout(titles)
        top.addStretch()

        seg = QFrame()
        seg.setObjectName("segment")
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(4, 4, 4, 4)
        sl.setSpacing(4)
        self.mode_group = QButtonGroup(self)
        for i, (mode, label, tip) in enumerate((
                (LETTER, "Harf", "Harf modu (1)"), (WORD, "Kelime", "Kelime modu (2)"))):
            b = button(label, lambda _=False, m=mode: self.set_mode(m), "seg", tip)
            b.setCheckable(True)
            self.mode_group.addButton(b, i)
            sl.addWidget(b)
        if not self.word_available:
            self.mode_group.button(1).setEnabled(False)
            self.mode_group.button(1).setToolTip("Kelime modeli yok: python main.py train-words")
        top.addWidget(seg)
        top.addStretch()

        self.fs_btn = button("⛶  Tam ekran", self.toggle_fullscreen, "ghost", "Tam ekran (F11)")
        top.addWidget(self.fs_btn)
        return top

    def _build_caption(self):
        cap = QFrame()
        cap.setObjectName("caption")
        lay = QVBoxLayout(cap)
        lay.setContentsMargins(20, 14, 16, 14)
        lay.setSpacing(10)
        self.caption = QLabel()
        self.caption.setWordWrap(True)
        self.caption.setMinimumHeight(56)
        self.caption.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.caption)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.speak_btn = button("Seslendir", self.speak, "primary", "Metni sesli oku (Enter)")
        self.speak_btn.setIcon(self.style().standardIcon(QStyle.SP_MediaVolume))
        self.speak_btn.setEnabled(self.tts is not None)
        row.addWidget(self.speak_btn)
        row.addSpacing(6)
        for text, fn, tip in (("Boşluk", self.add_space, "Boşluk"),
                              ("⌫  Sil", self.backspace, "Son karakteri sil (Backspace)"),
                              ("Kelime sil", self.delete_word, "Son kelimeyi sil (Ctrl+Backspace)"),
                              ("Temizle", self.clear, "Metni temizle")):
            row.addWidget(button(text, fn, tip=tip))
        row.addStretch()
        row.addWidget(button("Kopyala", self.copy, "ghost", "Panoya kopyala (Ctrl+C)"))
        row.addWidget(button("Kaydet", self.save, "ghost", "Metni dosyaya kaydet (Ctrl+S)"))
        lay.addLayout(row)
        return cap

    def _build_side(self):
        side = QWidget()
        side.setFixedWidth(370)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        tabs = QHBoxLayout()
        tabs.setSpacing(18)
        self.tab_group = QButtonGroup(self)
        self.stack = QStackedWidget()
        for i, (label, page) in enumerate((("Canlı", self._page_live()),
                                           ("Sözlük", self._page_dict()),
                                           ("Ayarlar", self._page_settings()))):
            b = button(label, lambda _=False, k=i: self.show_tab(k), "tab")
            b.setCheckable(True)
            self.tab_group.addButton(b, i)
            tabs.addWidget(b)
            self.stack.addWidget(page)
        tabs.addStretch()
        lay.addLayout(tabs)
        lay.addWidget(self.stack, 1)
        self.show_tab(0)
        return side

    def _page_live(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        c, cl = card("Tahmin")
        self.conf_label = QLabel("güven: –")
        self.conf_label.setObjectName("muted")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        self.top_rows = []
        for i in range(3):
            name, b, pct = QLabel("–"), bar(), QLabel("")
            name.setMinimumWidth(110)
            if i == 0:
                name.setStyleSheet("font-size: 13pt; font-weight: 700;")
            pct.setObjectName("muted")
            pct.setMinimumWidth(42)
            pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(name, i, 0)
            grid.addWidget(b, i, 1)
            grid.addWidget(pct, i, 2)
            self.top_rows.append((name, b, pct))
        cl.addLayout(grid)
        cl.addWidget(self.conf_label)
        lay.addWidget(c)

        c, cl = card("Nasıl kullanılır")
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setObjectName("muted")
        cl.addWidget(self.hint)
        lay.addWidget(c)

        c, cl = card("Geçmiş")
        self.history = QListWidget()
        self.history.setFocusPolicy(Qt.NoFocus)
        cl.addWidget(self.history, 1)
        lay.addWidget(c, 1)
        return page

    def _page_dict(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        c, cl = card()
        self.dict_title = QLabel()
        self.dict_title.setObjectName("cardTitle")
        cl.addWidget(self.dict_title)
        self.dict_info = QLabel()
        self.dict_info.setObjectName("muted")
        self.dict_info.setWordWrap(True)
        cl.addWidget(self.dict_info)
        self.skeleton = SkeletonView()
        cl.addWidget(self.skeleton)
        self.dict_list = QListWidget()
        self.dict_list.setObjectName("dict")
        self.dict_list.setFocusPolicy(Qt.NoFocus)
        self.dict_list.itemClicked.connect(self.on_dict_click)
        cl.addWidget(self.dict_list, 1)
        lay.addWidget(c, 1)
        return page

    def _page_settings(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        c, cl = card("Tanıma")
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(14)
        self.conf_slider, self.conf_value = self._slider(30, 95, self.on_conf_slider)
        g.addWidget(QLabel("Güven eşiği"), 0, 0)
        g.addWidget(self.conf_slider, 0, 1)
        g.addWidget(self.conf_value, 0, 2)
        self.hold_slider, self.hold_value = self._slider(4, 20, self.on_hold_slider)
        self.hold_slider.setValue(int(HOLD_SEC * 10))
        self.hold_label = QLabel("Harf bekleme")
        g.addWidget(self.hold_label, 1, 0)
        g.addWidget(self.hold_slider, 1, 1)
        g.addWidget(self.hold_value, 1, 2)
        cl.addLayout(g)
        expl = QLabel("Güven eşiği yükseldikçe daha az ama daha emin tahmin metne eklenir.")
        expl.setObjectName("muted")
        expl.setWordWrap(True)
        cl.addWidget(expl)
        lay.addWidget(c)

        c, cl = card("Görünüm")
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(14)
        self.font_slider, self.font_value = self._slider(14, 40, self.on_font_slider)
        g.addWidget(QLabel("Metin boyutu"), 0, 0)
        g.addWidget(self.font_slider, 0, 1)
        g.addWidget(self.font_value, 0, 2)
        cl.addLayout(g)
        self.skel = QCheckBox("Kamerada iskeleti göster")
        self.skel.setChecked(True)
        self.skel.setFocusPolicy(Qt.NoFocus)
        self.skel.toggled.connect(lambda v: setattr(self.worker, "draw", v))
        cl.addWidget(self.skel)
        lay.addWidget(c)

        c, cl = card("Ses ve kamera")
        self.auto_speak = QCheckBox("Tanınan her kelimeyi otomatik seslendir")
        self.auto_speak.setFocusPolicy(Qt.NoFocus)
        self.auto_speak.setEnabled(self.tts is not None)
        cl.addWidget(self.auto_speak)
        if self.tts is None:
            note = QLabel("Bu sistemde metin okuma (seslendirme) kullanılamıyor.")
            note.setObjectName("muted")
            cl.addWidget(note)
        row = QHBoxLayout()
        row.addWidget(QLabel("Kamera"))
        row.addStretch()
        self.cam = QComboBox()
        self.cam.addItems([f"Kamera {i}" for i in range(4)])
        self.cam.setFocusPolicy(Qt.NoFocus)
        self.cam.currentIndexChanged.connect(lambda i: self.worker.set_camera(i))
        row.addWidget(self.cam)
        cl.addLayout(row)
        lay.addWidget(c)

        c, cl = card("Kısayollar")
        keys = QLabel("1 / 2  mod  ·  Boşluk  ·  Backspace  sil\n"
                      "Ctrl+Backspace  kelime sil  ·  Enter  seslendir\n"
                      "Ctrl+C  kopyala  ·  Ctrl+S  kaydet  ·  F11  tam ekran")
        keys.setObjectName("muted")
        cl.addWidget(keys)
        lay.addWidget(c)
        lay.addStretch()
        self.font_slider.setValue(24)
        return page

    def _slider(self, lo, hi, fn):
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setFocusPolicy(Qt.NoFocus)
        v = QLabel()
        v.setMinimumWidth(48)
        v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        s.valueChanged.connect(fn)
        return s, v

    def _shortcuts(self):
        for key, fn in (("1", lambda: self.set_mode(LETTER)),
                        ("2", lambda: self.set_mode(WORD)),
                        ("Space", self.add_space), ("Backspace", self.backspace),
                        ("Ctrl+Backspace", self.delete_word), ("Return", self.speak),
                        ("Enter", self.speak), ("Ctrl+C", self.copy), ("Ctrl+S", self.save),
                        ("F11", self.toggle_fullscreen), ("Escape", self.exit_fullscreen)):
            QShortcut(QKeySequence(key), self, activated=fn)

    # ------------------------------------------------------------ mod / sekme
    def set_mode(self, mode):
        if mode == WORD and not self.word_available:
            return
        self.mode = mode
        self.mode_group.button(0 if mode == LETTER else 1).setChecked(True)
        self.worker.set_mode(mode)
        is_letter = mode == LETTER
        self.subtitle.setText("Harf modu  ·  MediaPipe Hands + MLP" if is_letter
                              else "Kelime modu  ·  MediaPipe Holistic + GRU")
        self.hint.setText(
            "Harfi kameraya gösterin ve yaklaşık 1 saniye sabit tutun. Sol alttaki halka "
            "dolunca harf metne eklenir. Aynı harfi tekrar yazmak için eli çekip yeniden "
            "gösterin." if is_letter else
            "Belinizden yukarısı görünecek şekilde durun. Ellerinizi kaldırıp işareti yapın, "
            "sonra indirin. Kayıt sırasında görüntü kırmızı çerçeveyle işaretlenir; işaret "
            "bitince kelime metne eklenir.")
        for w in (self.hold_label, self.hold_slider, self.hold_value):
            w.setVisible(is_letter)
        thr = self.worker.letter_conf if is_letter else self.worker.word_conf
        self.conf_slider.blockSignals(True)
        self.conf_slider.setValue(int(round(thr * 100)))
        self.conf_slider.blockSignals(False)
        self.conf_value.setText(f"%{int(round(thr * 100))}")
        self.last_word = None
        self._fill_dict()

    def show_tab(self, i):
        self.tab_group.button(i).setChecked(True)
        self.stack.setCurrentIndex(i)
        if i != 1:
            self.skeleton.stop()

    def _fill_dict(self):
        self.dict_list.clear()
        self.skeleton.stop()
        self.skeleton.seq = None
        self.skeleton.update()
        if self.mode == LETTER:
            self.dict_title.setText(f"TANINAN HARFLER ({len(self.letter_classes)})")
            self.dict_info.setText("Harf modu bu harfleri tanır.")
            self.skeleton.hide()
            self.dict_list.setViewMode(QListWidget.IconMode)
            self.dict_list.setMovement(QListWidget.Static)
            self.dict_list.setResizeMode(QListWidget.Adjust)
            self.dict_list.setGridSize(QSize(58, 58))
            for c in self.letter_classes:
                it = QListWidgetItem(c)
                it.setTextAlignment(Qt.AlignCenter)
                it.setFont(QFont("Segoe UI", 16, QFont.Bold))
                it.setSizeHint(QSize(52, 52))
                self.dict_list.addItem(it)
        else:
            self.dict_title.setText(f"TANINAN KELİMELER ({len(self.word_items)})")
            has_data = any(preview_sequence(k)[0] is not None for k, _ in self.word_items[:1])
            self.dict_info.setText("Bir kelimeye tıklayın; işaretin nasıl yapıldığı iskelet "
                                   "animasyonu olarak oynatılır." if has_data else
                                   "Önizleme için AUTSL verisi gerekli "
                                   "(python main.py import-csv ...).")
            self.skeleton.setVisible(has_data)
            self.dict_list.setViewMode(QListWidget.ListMode)
            self.dict_list.setGridSize(QSize())
            for key, label in sorted(self.word_items, key=lambda kv: tr_key(kv[1])):
                it = QListWidgetItem(label)
                it.setData(Qt.UserRole, key)
                self.dict_list.addItem(it)

    def on_dict_click(self, item):
        key = item.data(Qt.UserRole)
        if not key:
            return
        seq, fps = preview_sequence(key)
        if seq is not None:
            self.skeleton.play(seq, item.text(), fps)

    # ------------------------------------------------------------ işçi sinyalleri
    def on_error(self, msg):
        self.video.message = msg
        self.video.set_overlay({"status": msg, "status_color": RED})
        self.video.update()

    def on_state(self, st):
        if st["mode"] != self.mode:
            return
        thr, conf = st["threshold"], st["conf"]
        ov = {"fps": st["fps"], "status": st["detail"]}

        if st["mode"] == LETTER:
            ov["status_color"] = GREEN if st["detected"] else MUTED
            if st["detected"]:
                letter = st["main"]
                ov.update(badge=letter or "?", badge_color=GREEN if letter else AMBER,
                          ring=st["progress"], ring_color=BLUE)
        else:
            rec = st["recording"]
            ov["recording"] = rec
            ov["status_color"] = RED if rec else (GREEN if st["detected"] else MUTED)
            if rec:
                ov.update(badge="●", badge_color=RED,
                          ring=min(1.0, st["rec_frames"] / 90), ring_color=RED)
            elif st["rejected"]:
                ov.update(status="Emin değilim, işareti tekrar deneyin", status_color=AMBER,
                          badge="?", badge_color=AMBER)
            elif self.last_word:
                ov.update(badge=self.last_word, badge_color=GREEN, ring=conf, ring_color=GREEN)
        self.video.set_overlay(ov)

        self.conf_label.setText(f"güven %{conf * 100:.0f}  ·  eşik %{thr * 100:.0f}"
                                if conf > 0 else f"eşik %{thr * 100:.0f}")
        top3 = st["top3"]
        for i, (name, b, pct) in enumerate(self.top_rows):
            if i < len(top3):
                label, p = top3[i]
                name.setText(label)
                set_bar(b, p, GREEN if (i == 0 and p >= thr) else (AMBER if i == 0 else BLUE))
                pct.setText(f"%{p * 100:.0f}")
            else:
                name.setText("–")
                set_bar(b, 0, BLUE)
                pct.setText("")

    def on_appended(self, kind, value, prob):
        if kind == WORD:
            if self.text and not self.text.endswith(" "):
                self.text += " "
            self.text += value
            self.last_word = value
            if self.auto_speak.isChecked() and self.tts:
                self.tts.say(value)
        else:
            self.text += value
        self.video.toast(value, f"güven %{prob * 100:.0f}")
        self.history.insertItem(0, f"{time.strftime('%H:%M:%S')}    {value}    "
                                   f"%{prob * 100:.0f}")
        while self.history.count() > 100:
            self.history.takeItem(self.history.count() - 1)
        self._render_text()

    # ------------------------------------------------------------ ayarlar
    def on_conf_slider(self, v):
        self.conf_value.setText(f"%{v}")
        if self.mode == LETTER:
            self.worker.letter_conf = v / 100
        else:
            self.worker.word_conf = v / 100

    def on_hold_slider(self, v):
        self.worker.letter_hold = v / 10
        self.hold_value.setText(f"{v / 10:.1f} sn")

    def on_font_slider(self, v):
        self.font_value.setText(f"{v} pt")
        self._render_text()

    # ------------------------------------------------------------ metin
    def add_space(self):
        self.text += " "
        self._render_text()

    def backspace(self):
        self.text = self.text[:-1]
        self._render_text()

    def delete_word(self):
        stripped = self.text.rstrip()
        cut = stripped.rfind(" ")
        self.text = stripped[:cut + 1] if cut >= 0 else ""
        self._render_text()

    def clear(self):
        self.text = ""
        self._render_text()

    def copy(self):
        QApplication.clipboard().setText(self.text)
        self.video.toast("Kopyalandı")

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Metni kaydet",
                                              str(Path.home() / "isaret_metni.txt"),
                                              "Metin dosyası (*.txt)")
        if path:
            Path(path).write_text(self.text, encoding="utf-8")
            self.video.toast("Kaydedildi")

    def speak(self):
        if not self.tts:
            return
        from PySide6.QtTextToSpeech import QTextToSpeech
        if self.tts.state() == QTextToSpeech.State.Speaking:
            self.tts.stop()
        elif self.text.strip():
            self.tts.say(self.text.strip())

    def _render_text(self):
        size = self.font_slider.value() if hasattr(self, "font_slider") else 24
        if self.text:
            self.caption.setStyleSheet(f"color: {TEXT}; font-size: {size}pt; font-weight: 600;")
            self.caption.setText(self.text)
        else:
            self.caption.setStyleSheet(f"color: {FAINT}; font-size: {size}pt;")
            self.caption.setText("Tanınan harf ve kelimeler burada birikir…")

    # ------------------------------------------------------------ pencere
    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.exit_fullscreen()
        else:
            self.showFullScreen()
            self.fs_btn.setText("⛶  Tam ekrandan çık")

    def exit_fullscreen(self):
        if self.isFullScreen():
            self.showMaximized()
            self.fs_btn.setText("⛶  Tam ekran")

    def closeEvent(self, e):
        self.worker.stop()
        super().closeEvent(e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0",
                        help="kamera numarası veya video dosyası (varsayılan 0)")
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Türk İşaret Dili Tanıma")
    if not MODEL_PATH.exists():
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.critical(None, "Model bulunamadı",
                             f"{MODEL_PATH}\n\nÖnce harf modelini eğitin:\npython main.py train")
        return
    win = MainWindow(source)
    win.showMaximized()
    app.exec()


if __name__ == "__main__":
    main()
