"""Lectura de los campos IMPRESOS del documento (OCR por etiqueta), para cuando no hay MRZ legible.

Sirve para el anverso de la cedula 2023, la pagina de datos de un pasaporte y la cedula antigua
(sin MRZ). Se hace OCR general sobre la tarjeta enderezada y, para cada campo, se localiza su
etiqueta (NOMBRES, APELLIDOS, FECHA DE NACIMIENTO...) y se toma el texto que esta debajo.

Importante: a diferencia de la MRZ NO hay digitos de control. Un digito mal leido da un dato
equivocado sin que nada lo detecte; por eso el resultado va marcado `source: "ocr"` y
`status: "REVIEW"`, y solo se devuelve si la fecha de nacimiento es una fecha real y plausible.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from dataclasses import dataclass
from datetime import date
from typing import Any

import cv2
import numpy as np

from servicio_mrz import trace
from servicio_mrz.contract import (
    ADULT_AGE,
    age_at,
    suggested_category,
    today_in_bolivia,
)
from servicio_mrz.mrz.countries import VALID_CODES

_MONTHS = {
    "ENE": 1, "ENERO": 1, "JAN": 1, "FEB": 2, "FEBRERO": 2, "MAR": 3, "MARZO": 3, "ABR": 4,
    "ABRIL": 4, "APR": 4, "MAY": 5, "MAYO": 5, "JUN": 6, "JUNIO": 6, "JUL": 7, "JULIO": 7,
    "AGO": 8, "AGOSTO": 8, "AUG": 8, "SEP": 9, "SET": 9, "SEPTIEMBRE": 9, "SETIEMBRE": 9,
    "OCT": 10, "OCTUBRE": 10, "NOV": 11, "NOVIEMBRE": 11, "DIC": 12, "DICIEMBRE": 12, "DEC": 12,
}  # fmt: skip
_DIGIT_FIX = str.maketrans("OoIlLSBZ", "00111582")
_DAY_FIX = {**_DIGIT_FIX, ord("D"): "0"}  # en el dia, el OCR lee a veces el 0 como 'D'
_ENGLISH = ("JAN", "APR", "AUG", "DEC")
_FULL_MONTHS = {k: n for k, n in _MONTHS.items() if len(k) >= 4 and k not in _ENGLISH}


def _distance(a: str, b: str) -> int:
    """Distancia de edicion (insertar, borrar o cambiar una letra)."""
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        row = [i]
        for j, cb in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = row
    return previous[-1]


def _month_number(token: str) -> int | None:
    """Mes de una palabra del OCR: exacta o, si esta deformada, la unica de las 12 mas cercana.

    Medido en carnets antiguos reales: 'Abrl', 'Abrll' y 'Abnil' (Abril), a veces pegado al 'de'
    siguiente ('Abrllde'). Se acepta un error en nombres cortos y hasta dos en los largos, y solo si
    un mes queda estrictamente mas cerca que los demas (si hay empate se descarta).
    """
    if token in _MONTHS:
        return _MONTHS[token]
    for candidate in dict.fromkeys((token, token.removesuffix("DE"), token.removeprefix("DE"))):
        if candidate in _MONTHS:
            return _MONTHS[candidate]
        if len(candidate) < 4:
            continue
        ranked = sorted((_distance(candidate, name), name) for name in _FULL_MONTHS)
        best, name = ranked[0]
        if best <= (1 if len(name) <= 5 else 2) and (len(ranked) < 2 or ranked[1][0] > best):
            return _FULL_MONTHS[name]
    return None


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    # Mismo texto con los espacios recuperados con un hueco mas pequeno (LOOSE_GAP). Solo se calcula
    # cuando el texto normal no trae ningun espacio y es largo (palabras pegadas, p. ej. un nombre
    # en negrita); es un respaldo, el que manda es `text`.
    loose: str = ""

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return max(self.y1 - self.y0, 1.0)

    @property
    def key(self) -> str:
        return _key(self.text)


def _key(text: str) -> str:
    """Mayusculas, sin tildes ni signos: para reconocer etiquetas aunque el OCR las deforme."""
    text = unicodedata.normalize("NFKD", text.upper())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^A-Z0-9]", "", text)


def _letters_only(text: str) -> str:
    return re.sub(r"[^A-Za-z]", "", text)


def _name(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.upper())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^A-Z ]", " ", text).split())


def parse_date(text: str, today: date | None = None) -> date | None:
    """dd/mm/aaaa, dd/MES/MON/aaaa (pasaporte) o 'd de Enero de aaaa' (cedula antigua).

    El OCR lee a veces 'de' como 'do'/'da'/'d' y la O del mes como cero ('30 da 0ctubre d 2000').
    """
    today = today or today_in_bolivia()
    # una 'g' minuscula pegada a digitos es un 9 (medido: el ano '1989' leido como '198g'); se
    # cambia antes de pasar a mayusculas, donde ya no se distinguiria de la 'G' de un nombre
    text = re.sub(r"(?<=\d)g|g(?=\d)", "9", text)
    t = unicodedata.normalize("NFKD", text.upper())
    t = "".join(c for c in t if not unicodedata.combining(c))
    day = month = year = None
    m = re.search(r"(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{4})", t.translate(_DIGIT_FIX))
    if m:
        day, month, year = int(m[1]), int(m[2]), int(m[3])
    else:
        m = re.search(
            r"([0-9OILlS][0-9OILlSD]?)\s*(?:D[EOA]?\s*)?[/\-. ]*\s*(0?[A-Z]{3,10})\s*"
            r"(?:D[EOA]?|[/\-. ])*\s*"
            r"(?:[A-Z]{3}\s*[/\-. ]*\s*)?([0-9OILlSBZ]{4})",
            t,
        )
        month_found = _month_number(m[2].replace("0", "O")) if m else None
        if m and month_found is not None:
            day, month, year = (
                int(m[1].translate(_DAY_FIX)),
                month_found,
                int(m[3].translate(_DIGIT_FIX)),
            )
    if day is None:
        return None
    try:
        found = date(year, month, day)
    except ValueError:
        return None
    return found if 1900 <= found.year <= today.year and found <= today else None


def _below(label: Box, boxes: list[Box], width: float, height: float, skip: set[str]) -> Box | None:
    """Caja justo debajo de la etiqueta (alineada a su izquierda), que no sea otra etiqueta."""
    best, best_dy = None, 0.0
    for b in boxes:
        if b is label or b.key in skip or any(k in b.key for k in skip if len(k) > 5):
            continue
        dy = b.y0 - label.y1
        if dy < -0.5 * label.h or dy > 0.12 * height or abs(b.x0 - label.x0) > 0.07 * width:
            continue
        if best is None or dy < best_dy:
            best, best_dy = b, dy
    return best


def _below_lines(
    label: Box, boxes: list[Box], width: float, height: float, skip: set[str], lines: int = 1
) -> str:
    """Texto debajo de la etiqueta; un nombre largo puede ocupar una segunda linea."""
    parts: list[str] = []
    anchor = label
    for _ in range(lines):
        nxt = _below(anchor, boxes, width, height, skip)
        # la 2a linea debe quedar pegada a la 1a (hueco < 1 alto de linea), no ser otro campo
        if nxt is None or (parts and nxt.y0 - anchor.y1 > 0.9 * anchor.h):
            break
        parts.append(nxt.text.strip())
        anchor = nxt
    return " ".join(parts)


def _right_of(label: Box, boxes: list[Box], width: float) -> Box | None:
    cands = [
        b
        for b in boxes
        if b is not label
        and b.x0 >= label.x1 - 0.01 * width
        and abs(b.cy - label.cy) < 0.7 * label.h
    ]
    return min(cands, key=lambda b: b.x0) if cands else None


def _find(boxes: list[Box], *needles: str) -> Box | None:
    for b in boxes:
        if any(n in b.key for n in needles):
            return b
    return None


_LABELS = {
    "NOMBRES", "APELLIDOS", "SERIE", "SECCION", "FECHADENACIMIENTO", "FECHADEEMISION",
    "FECHADEEXPIRACION", "SURNAMES", "GIVENNAMES", "NACIONALIDAD", "NATIONALITY", "SEXO",
    "LUGARDENACIMIENTO", "DATEOFBIRTH", "PLACEOFBIRTH", "DATEOFISSUE", "DATEOFEXPIRY",
    "PASAPORTE", "PASSPORT", "FIRMA", "SIGNATURE", "TIPO", "CODIGODELPAIS",
}  # fmt: skip


def _orient(boxes: list[Box], width: float, height: float) -> list[Box]:
    """Si la tarjeta esta boca abajo (encabezado abajo), gira las coordenadas 180 grados."""
    head = _find(
        boxes, "ESTADOPLURINACIONAL", "SERVICIOGENERAL", "PASAPORTE", "PASSPORT", "CEDULADE"
    )
    if head is not None and head.cy > 0.6 * height:
        return [
            Box(width - b.x1, height - b.y1, width - b.x0, height - b.y0, b.text) for b in boxes
        ]
    return boxes


def _result(
    doc_type: str,
    first: str,
    last: str,
    number: str,
    nationality: str,
    born: date,
    layout: str,
    extra_reasons: tuple[str, ...] = (),
    samaipateno: bool | None = None,
) -> dict[str, Any]:
    today = today_in_bolivia()
    age = age_at(born, today)
    return {
        "documentType": doc_type,
        "documentModel": layout,
        "fields": {
            "firstNames": first,
            "lastNames": last,
            "documentNumber": number,
            "nationality": nationality,
            "birthDate": born.isoformat(),
        },
        "age": age,
        "isAdult": age >= ADULT_AGE,
        "isSamaipateno": samaipateno,
        "suggestedCategory": suggested_category(nationality, age, samaipateno),
        "categoryMatches": None,
        "source": "ocr",
        "requiresManualEntry": False,
        "status": "REVIEW",
        "reasons": [
            "SIN_DIGITOS_DE_CONTROL",
            *(["NOMBRES_NO_LEIDOS"] if not (first or last) else []),
            *(["NUMERO_NO_LEIDO"] if not number else []),
            *extra_reasons,
        ],
    }


def _value(box: Box | None) -> str:
    return box.text.strip() if box else ""


def parse_fields(boxes: list[Box], width: float, height: float) -> dict[str, Any] | None:
    """Campos del documento a partir de las cajas de texto del OCR. None si no hay fecha valida."""
    boxes = _orient(boxes, width, height)
    keys = " ".join(b.key for b in boxes)
    is_passport = "SURNAMES" in keys or "GIVENNAMES" in keys or "PASSPORT" in keys
    if "NACIDOEL" in keys and "CERTIFICA" in keys:
        return _old_ci(boxes, width, height)
    skip = _LABELS
    dob_label = _find(boxes, "FECHADENACIMIENTO", "DATEOFBIRTH")
    born = parse_date(_value(_below(dob_label, boxes, width, height, skip))) if dob_label else None
    if born is None:
        return None
    surname_label = _find(boxes, "APELLIDOS", "SURNAMES")
    given_label = _find(boxes, "NOMBRES", "GIVENNAMES")
    last = _name(_below_lines(surname_label, boxes, width, height, skip)) if surname_label else ""
    first = _name(_below_lines(given_label, boxes, width, height, skip)) if given_label else ""
    if is_passport:
        serial = _find(boxes, "SERIE", "SERIAL")
        number = (
            re.sub(r"[^A-Z0-9]", "", _key(_value(_below(serial, boxes, width, height, skip))))
            if serial
            else ""
        )
        code = _find(boxes, "CODIGODELPAIS", "COUNTRYCODE")
        nat = _key(_value(_below(code, boxes, width, height, skip))) if code else ""
        nat = nat if nat in VALID_CODES else ("BOL" if "BOLIVIANA" in keys else "")
        return _result("PASSPORT", first, last, number, nat, born, "passport-viz")
    number = ""
    for b in boxes:  # "N° 1234567" (arriba a la derecha)
        m = re.search(
            r"N\s*[°º0oO]?\s*[:.]?\s*(\d[\d .]{4,11})", b.text.upper().translate(_DIGIT_FIX)
        )
        if m and b.x0 > 0.55 * width and b.cy < 0.35 * height:
            number = re.sub(r"\D", "", m[1])
            break
    if not (first or last):
        return None
    return _result("CI_BO", first, last, number, "BOL", born, "ci-2023-front")


def _old_ci(boxes: list[Box], width: float, height: float) -> dict[str, Any] | None:
    """Reverso de la cedula antigua: 'A: nombre completo' y 'Nacido el 5 de Marzo de 1985'."""
    nacido = _find(boxes, "NACIDOEL")
    born = parse_date(nacido.text) if nacido else None
    if born is None:
        return None
    a = next(
        (b for b in boxes if b.key in ("A", "A1") or b.key.startswith("A") and len(b.key) <= 2),
        None,
    )
    full = _name(_value(_right_of(a, boxes, width))) if a else ""
    words = full.split()
    cut = max(len(words) - 2, 1) if len(words) > 1 else len(words)  # dos apellidos al final
    number = ""
    for b in boxes:
        m = re.search(
            r"(\d[\d ]{5,10}\d)\s*[-\s]?\s*\d{0,2}\s*-?\s*[A-Z]?\d?", b.text.translate(_DIGIT_FIX)
        )
        if m and b.cy > 0.75 * height and b.x0 < 0.4 * width:
            number = re.sub(r"\D", "", m[1])[:8]
            break
    # el reverso trae el nombre completo en una sola linea: la division nombres/apellidos es una
    # estimacion (convencion: los dos ultimos terminos son los apellidos) y se avisa
    return _result(
        "CI_BO",
        " ".join(words[:cut]),
        " ".join(words[cut:]),
        number,
        "BOL",
        born,
        "ci-old-back",
        extra_reasons=("DIVISION_DE_NOMBRES_ESTIMADA",) if len(words) > 1 else (),
    )


WORD_GAP = (
    0.6  # hueco entre caracteres, en anchos medios de caracter, a partir del cual hay un espacio
)
LOOSE_GAP = 0.3  # umbral del respaldo para palabras pegadas (ver Box.loose)
_GLUED_MIN_LETTERS = 12  # sin espacios y mas largo que esto: probablemente varias palabras


def _with_spaces(text: str, char_boxes: list, chars: list, gap: float = WORD_GAP) -> str:
    """Reconstruye los espacios que el reconocedor omite, mirando el hueco entre caracteres.

    El OCR a veces une palabras en negrita ('MARIALUISA'): su texto no trae el espacio, pero las
    cajas por caracter si muestran el hueco.
    """
    if not chars or len(chars) != len(char_boxes):
        return text
    spans = [(min(p[0] for p in b), max(p[0] for p in b)) for b in char_boxes]
    widths = [x1 - x0 for (x0, x1), c in zip(spans, chars, strict=True) if c.strip()]
    if not widths:
        return text
    limit = gap * float(np.median(widths))
    out = []
    for k, ch in enumerate(chars):
        if k and ch.strip() and chars[k - 1].strip() and spans[k][0] - spans[k - 1][1] > limit:
            out.append(" ")
        out.append(ch)
    return "".join(out)


_native = threading.local()


def _allow_native_detection(engine: Any) -> None:
    """RapidOCR agranda toda imagen cuyo lado menor mida < 736 px hasta llegar a 736
    (`limit_type: min`): una franja de 1024x204 se procesaba como 3700x736 (3.6x de aumento) para
    leer texto que ya se lee bien al tamano original. Medido: la deteccion era el 80 % de la
    lectura de una franja. Con `native_det=True` (hilo actual) la deteccion usa el tamano
    original: 4.4x mas rapido, mismo resultado en las fotos probadas. El resto no cambia.
    """
    detector = engine.text_det
    if getattr(detector, "_native_patched", False):
        return
    from rapidocr_onnxruntime.ch_ppocr_det.utils import DetPreProcess

    original = detector.get_preprocess

    def get_preprocess(max_wh: int):
        if getattr(_native, "on", False):  # 'max' no agranda: solo reduce lo muy grande
            side = 960 if max_wh < 960 else 1500 if max_wh < 1500 else 2000
            return DetPreProcess(side, "max", detector.mean, detector.std)
        return original(max_wh)

    detector.get_preprocess = get_preprocess
    detector._native_patched = True


def read_boxes(
    engine: Any, img: np.ndarray, use_cls: bool = True, native_det: bool = False
) -> tuple[list[Box], float, float]:
    """OCR general (deteccion + reconocimiento) y cajas de texto en coordenadas de `img`.

    `use_cls=False` omite el clasificador de giro de cada caja (texto siempre derecho): con las
    plantillas fijas da el mismo resultado en ~1/3 del tiempo (medido en carnets antiguos).
    """
    if native_det:
        _allow_native_detection(engine)
    _native.on = native_det
    try:
        with trace.span(
            "ocr_completo", ancho=int(img.shape[1]), alto=int(img.shape[0]), nativo=native_det
        ) as t:
            result, _ = engine(img, return_word_box=True, use_cls=use_cls)
            t["cajas"] = len(result or [])
    finally:
        _native.on = False
    trace.count("ocr_completo")
    boxes = []
    for item in result or []:
        points, text = item[0], item[1]
        loose = ""
        if len(item) >= 5:
            text = _with_spaces(text, item[3], item[4])
            if " " not in text and len(_letters_only(text)) >= _GLUED_MIN_LETTERS:
                loose = _with_spaces(text, item[3], item[4], LOOSE_GAP)
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        boxes.append(Box(min(xs), min(ys), max(xs), max(ys), text, loose))
    return boxes, float(img.shape[1]), float(img.shape[0])


def _prepare(img: np.ndarray) -> np.ndarray:
    """Tarjeta enderezada si se localiza; si ya es un recorte, entero; si no, reducida."""
    return _prepare_located(img)[0]


def _prepare_located(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Igual que `_prepare`, y si la imagen salio de localizar una tarjeta (no de un respaldo)."""
    from servicio_mrz import cardfinder

    try:
        located = cardfinder.locate_card(img)
    except Exception:
        located = None
    if located is None:
        # el localizador no es invariante al giro: probar el cuadro girado 180 grados
        upside = cv2.rotate(img, cv2.ROTATE_180)
        try:
            again = cardfinder.locate_card(upside)
        except Exception:
            again = None
        if again is not None:
            return cardfinder.warp_card(upside, again).image, True
    if located is not None:
        return cardfinder.warp_card(img, located).image, True
    whole = cardfinder.whole_image_as_card(img)
    if whole is not None:
        return whole.image, False
    scale = min(1.0, 1024 / max(img.shape[:2]))
    return (img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale)), False


def read_image(engine: Any, img: np.ndarray) -> dict[str, Any] | None:
    """Campos impresos de una foto de documento, o None si no se obtiene una fecha valida."""
    boxes, width, height = read_boxes(engine, _prepare(img))
    return parse_fields(boxes, width, height)
