"""
Kullanım (proje kök klasöründen):

  Harfler
    python main.py collect                      # harf verisi topla
    python main.py train [--test-person ali] [--rf]
    python main.py live                         # canlı harf tanıma (basit pencere)

  Kelimeler
    python main.py import-csv <mediapipe_output_*.csv ...>   # hazır AUTSL landmark CSV'leri
    python main.py autsl --videos <klasör> --labels <csv> [--split train]
    python main.py collect-words                # kendi kelime kaydın
    python main.py train-words [--epochs 80]
    python main.py live-words                   # canlı kelime tanıma (basit pencere)

  Arayüz
    python main.py app [--source video.mp4]     # arayüzlü uygulama (PySide6)
    python main.py app-tk                       # eski Tkinter arayüzü (sadece harf)
"""
import sys

MODES = {
    "collect": "src.training.collect_data",
    "train": "src.training.train_mlp",
    "live": "src.recognition.live_recognition",
    "import-csv": "src.training.import_landmark_csv",
    "autsl": "src.training.extract_autsl",
    "collect-words": "src.training.collect_words",
    "train-words": "src.training.train_words",
    "live-words": "src.recognition.live_words",
    "app": "src.interface.qt_app",
    "app-tk": "src.interface.app",
}

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "live"
    if mode not in MODES:
        print(__doc__)
        raise SystemExit(1)
    sys.argv = [sys.argv[0]] + sys.argv[2:]     # argparse'a modu verme
    import importlib
    importlib.import_module(MODES[mode]).main()
