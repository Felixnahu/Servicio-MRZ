"""Memoria corta de resultados que dependen solo de una imagen.

Una peticion lee la misma foto en varias etapas (MRZ, lugar de nacimiento, carnet antiguo) y
cada una volvia a localizar la tarjeta y a votar su sentido: en el totem (Intel N95) cada
repeticion cuesta de 0.5 a 1 s. Aqui se recuerdan los ultimos resultados por contenido de la imagen.

La clave es un hash de la imagen submuestreada (cada 6 pixeles) mas su forma: dos fotos distintas no
coinciden, y un giro de 180 grados da otra clave. Solo se guardan resultados pequenos (esquinas,
votos), nunca imagenes.
"""

from __future__ import annotations

import functools
import hashlib
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np

from servicio_mrz import trace

_STEP = 6
_SIZE = 12  # entradas recordadas por funcion: una peticion usa unas 2 fotos x ~3 variantes


def image_key(img: np.ndarray) -> tuple[Any, ...]:
    sample = np.ascontiguousarray(img[::_STEP, ::_STEP])
    return img.shape, hashlib.blake2b(sample.tobytes(), digest_size=12).digest()


def by_image(fn: Callable[..., Any] | None = None, *, owner_arg: bool = False) -> Any:
    """Recuerda `fn(imagen, ...)` o, con `owner_arg`, `fn(dueno, imagen, ...)`.

    El dueno (p. ej. el motor OCR) se compara por identidad: otro dueno no reutiliza el resultado.
    Las excepciones no se recuerdan. El resultado debe ser inmutable.
    """

    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        cache: OrderedDict[tuple[Any, ...], tuple[Any, Any]] = OrderedDict()
        lock = threading.Lock()

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            owner = args[0] if owner_arg else None
            image = args[1] if owner_arg else args[0]
            extra = (args[2:] if owner_arg else args[1:], tuple(sorted(kwargs.items())))
            if not isinstance(image, np.ndarray):
                return func(*args, **kwargs)
            key = (*image_key(image), extra)
            with lock:
                hit = cache.get(key)
                if hit is not None and hit[0] is owner:
                    cache.move_to_end(key)
                    trace.count(f"memo_acierto_{func.__name__}")
                    return hit[1]
            value = func(*args, **kwargs)
            with lock:
                cache[key] = (owner, value)
                while len(cache) > _SIZE:
                    cache.popitem(last=False)
            return value

        wrapper.cache_clear = cache.clear  # type: ignore[attr-defined]
        wrapper.__wrapped_uncached__ = func  # type: ignore[attr-defined]
        return wrapper

    return decorate(fn) if fn is not None else decorate
