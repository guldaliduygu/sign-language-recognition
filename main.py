"""
Kullanım (proje kök klasöründen):
    python main.py collect                      # veri topla
    python main.py train [--test-person ali] [--rf]
    python main.py live                         # canlı tanıma (basit pencere)
    python main.py app                          # arayüzlü uygulama
"""
import sys

MODES = {
    "collect": "src.training.collect_data",
    "train": "src.training.train_mlp",
    "live": "src.recognition.live_recognition",
    "app": "src.interface.app",
}

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "live"
    if mode not in MODES:
        print(__doc__)
        raise SystemExit(1)
    sys.argv = [sys.argv[0]] + sys.argv[2:]     # argparse'a modu verme
    import importlib
    importlib.import_module(MODES[mode]).main()