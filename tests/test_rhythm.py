import cv2
import numpy as np

from servicio_mrz import celldecode, mrzlines
from servicio_mrz.mrzlines import LineSegment


def _card(pitch: float | None, seed: int = 0) -> tuple[np.ndarray, LineSegment]:
    """Tarjeta blanca con una linea de 'glifos': periodicos (MRZ) o de ancho variable (texto)."""
    rng = np.random.default_rng(seed)
    card = np.full((645, 1024, 3), 235, np.uint8)
    y0, y1, x = 560, 600, 40
    while x < 980:
        if pitch is not None:
            step = pitch
            width = 12
        else:
            step = float(rng.uniform(8, 40))
            width = int(rng.integers(4, 20))
        cv2.rectangle(card, (int(x), y0 + 4), (int(x) + width, y1 - 4), (20, 20, 20), -1)
        x += step
    return card, LineSegment(y0, y1, 40, 980)


def test_a_fixed_pitch_line_has_mrz_rhythm():
    card, seg = _card(celldecode.PITCH_TD1)
    assert mrzlines.mrz_rhythm(card, [seg]) > mrzlines.MIN_RHYTHM + 0.3


def test_td3_pitch_is_also_recognised():
    card, seg = _card(celldecode.PITCH_TD3)
    assert mrzlines.mrz_rhythm(card, [seg]) > mrzlines.MIN_RHYTHM + 0.3


def test_proportional_text_has_no_mrz_rhythm():
    for seed in range(5):
        card, seg = _card(None, seed)
        assert mrzlines.mrz_rhythm(card, [seg]) < mrzlines.MIN_RHYTHM


def test_blank_or_tiny_lines_are_zero():
    blank = np.full((645, 1024, 3), 235, np.uint8)
    assert mrzlines.mrz_rhythm(blank, [LineSegment(560, 600, 40, 980)]) == 0.0
    assert mrzlines.line_rhythm(blank, LineSegment(10, 12, 0, 20), 29.5) == 0.0
