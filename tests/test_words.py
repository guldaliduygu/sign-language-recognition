"""
Kelime tanıma altyapısı için testler (kamera / AUTSL gerekmez, sentetik veri).

    python -m pytest tests          # pytest kuruluysa
    python tests/test_words.py      # pytest olmadan
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import holistic as H


def make_sequence(n_frames=40, kind=0, rest=8, rng=None):
    """
    Sentetik ham dizi: sabit omuzlar, sağ el başta/sonda aşağıda (pasif),
    ortada kind'e göre farklı bir yörünge çizer (aktif).
    """
    rng = rng or np.random.default_rng(0)
    seq = np.full((n_frames, H.N_POINTS, 3), np.nan, dtype=np.float32)
    ls, rs = np.array([0.6, 0.4]), np.array([0.4, 0.4])     # omuz genişliği 0.2
    hand_shape = rng.normal(0, 0.02, size=(21, 3))
    for t in range(n_frames):
        seq[t, :H.N_POSE, :2] = 0.5, 0.3
        seq[t, :H.N_POSE, 2] = 0
        seq[t, H.L_SHOULDER, :2] = ls
        seq[t, H.R_SHOULDER, :2] = rs
        if rest <= t < n_frames - rest:
            ph = (t - rest) / max(1, n_frames - 2 * rest) * 2 * np.pi
            if kind == 0:
                wrist = [0.45 + 0.05 * np.cos(ph), 0.45 + 0.05 * np.sin(ph)]
            elif kind == 1:
                wrist = [0.40, 0.40 + 0.1 * np.sin(ph)]
            else:
                wrist = [0.40 + 0.1 * np.sin(ph), 0.50]
        else:
            wrist = [0.40, 0.75]                      # eller aşağıda (pasif)
        seq[t, H.RH] = hand_shape + [*wrist, 0]
        seq[t, H.RH_WRIST] = [*wrist, 0]
    return seq + rng.normal(0, 0.002, seq.shape).astype(np.float32)


def test_feature_shapes():
    seq = make_sequence()
    f = H.sequence_features(seq)
    assert f.shape == (len(seq), H.FEATURE_DIM)
    assert np.isfinite(f).all()
    x = H.prepare(seq)
    assert x.shape == (H.SEQ_LEN, H.FEATURE_DIM)


def test_scale_and_shift_invariance():
    seq = make_sequence()
    moved = seq.copy()
    moved[:, :, :2] = seq[:, :, :2] * 1.7 + 0.1        # kamera uzaklığı/konumu farklı
    moved[:, :, 2] = seq[:, :, 2] * 1.7
    np.testing.assert_allclose(H.prepare(seq), H.prepare(moved), atol=1e-4)


def test_trim_removes_rest_frames():
    seq = make_sequence(n_frames=40, rest=10)
    trimmed = H.trim_active(seq, pad=0)
    assert trimmed is not None and len(trimmed) == 20
    assert H.trim_active(seq[:8]) is None             # sadece eller aşağıda


def test_missing_everything_is_safe():
    seq = np.full((5, H.N_POINTS, 3), np.nan, dtype=np.float32)
    x = H.prepare(seq)
    assert np.isfinite(x).all()


def test_resample_endpoints():
    f = np.arange(10, dtype=np.float32)[:, None]
    r = H.resample(f, 4)
    assert r[0, 0] == 0 and r[-1, 0] == 9


def test_augment_keeps_shape():
    rng = np.random.default_rng(1)
    seq = make_sequence()
    a = H.augment(seq, rng)
    assert a.shape[1:] == seq.shape[1:] and len(a) <= len(seq)
    assert H.prepare(a).shape == (H.SEQ_LEN, H.FEATURE_DIM)


def test_segmenter_finds_one_sign():
    from src.recognition.word_engine import Segmenter
    seg = Segmenter()
    seq = make_sequence(n_frames=60, rest=15)
    tail = np.repeat(seq[-1:], 20, axis=0)           # işaretten sonra eller aşağıda
    found = [s for s in (seg.push(f) for f in np.concatenate([seq, tail])) if s is not None]
    assert len(found) == 1
    assert 30 <= len(H.trim_active(found[0], pad=0)) <= 32


def test_fix_handedness_swaps_mislabeled_hands():
    seq = make_sequence()
    seq[:, H.L_WRIST_POSE, :2] = 0.6, 0.6                # vücudun sol bileği
    seq[:, H.R_WRIST_POSE, :2] = seq[:, H.RH_WRIST, :2]  # sağ bilek = sağ el
    wrong = seq.copy()                                   # etiketleri ters çevir
    wrong[:, H.LH], wrong[:, H.RH] = seq[:, H.RH], seq[:, H.LH]
    fixed = H.fix_handedness(wrong)
    np.testing.assert_array_equal(np.isnan(fixed[:, H.LH, 0]), np.isnan(seq[:, H.LH, 0]))
    np.testing.assert_allclose(fixed[:, H.RH], seq[:, H.RH])
    np.testing.assert_allclose(H.fix_handedness(seq)[:, H.RH], seq[:, H.RH])  # doğruysa dokunmaz


def test_model_forward():
    import torch
    from src.utils.word_model import SignGRU
    m = SignGRU(H.FEATURE_DIM, 5)
    out = m(torch.zeros(3, H.SEQ_LEN, H.FEATURE_DIM))
    assert out.shape == (3, 5)


def test_word_list_matches_autsl():
    import csv
    from src.utils.word_data import WORDS_DIR, load_word_list
    with open(WORDS_DIR / "autsl_sign_list.csv", encoding="utf-8") as f:
        autsl = {int(r["ClassId"]): r["TR"] for r in csv.DictReader(f)}
    for w in load_word_list():
        if w.class_id is not None:
            assert autsl[w.class_id] == w.key, (w.class_id, w.key)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("OK ", t.__name__)
    print(f"{len(tests)} test geçti")
