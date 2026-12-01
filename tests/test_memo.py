import contextlib

import numpy as np

from servicio_mrz import memo


def _img(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (60, 80, 3), dtype=np.uint8)


def test_same_image_content_is_computed_once():
    calls = []

    @memo.by_image
    def fn(img):
        calls.append(1)
        return int(img.sum())

    a = _img(1)
    assert fn(a) == fn(a.copy())
    assert len(calls) == 1
    fn(_img(2))
    assert len(calls) == 2


def test_rotated_image_is_a_different_key():
    calls = []

    @memo.by_image
    def fn(img):
        calls.append(1)

    a = _img(3)
    fn(a)
    fn(np.rot90(a, 2).copy())
    assert len(calls) == 2


def test_owner_is_compared_by_identity():
    calls = []

    @memo.by_image(owner_arg=True)
    def fn(owner, img):
        calls.append(owner)
        return owner

    a, one, two = _img(4), object(), object()
    assert fn(one, a) is one and fn(one, a) is one
    assert fn(two, a) is two
    assert len(calls) == 2


def test_exceptions_are_not_remembered():
    state = {"n": 0}

    @memo.by_image
    def fn(img):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("fallo puntual")
        return "ok"

    a = _img(5)
    with contextlib.suppress(RuntimeError):
        fn(a)
    assert fn(a) == "ok"
