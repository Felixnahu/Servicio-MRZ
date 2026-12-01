"""Banco A/B de una lectura completa (replica POST /mrz/leer) sobre pares de fotos reales.

Uso (con el codigo de la version a medir; simular el totem con 4 nucleos y 2 hilos):
    set PYTHONPATH=src
    cmd /c start /wait /b /affinity F00 .venv\\Scripts\\python.exe ^
        bench\\ab_lectura.py samples --out antes.json
    ... cambiar el codigo ...
    (igual, con --out despues.json --comparar antes.json)

Por cada par (*_0.jpg frente, *_1.jpg reverso, como los manda la app) sigue el mismo camino que
la app: MRZ por foto (reverso primero), lugar de nacimiento si es cedula 2023 y, si no hay MRZ,
carnet antiguo. Guarda el tiempo de cada etapa y una HUELLA (hash) del resultado: nunca imprime ni
guarda nombres, numeros ni fechas. `--comparar` dice si el resultado cambio o solo cambio el tiempo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import cv2

from servicio_mrz import contract
from servicio_mrz.ocr import MrzReader

IGNORED = {"kycMs", "duracionMs", "elapsedMs"}


def fingerprint(payload: dict | None) -> str:
    if payload is None:
        return "-"
    clean = {k: v for k, v in payload.items() if k not in IGNORED}
    raw = json.dumps(clean, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode()).hexdigest()[:10]


def read_pair(reader: MrzReader, images: list, budget_s: float) -> dict:
    stages: dict[str, float] = {}
    started = time.monotonic()
    order = [images[1], images[0]] if len(images) == 2 else list(images)
    outcome, payload = "ninguno", None
    for n, img in enumerate(order):
        t = time.monotonic()
        reading = reader.read_detailed(img)
        stages[f"mrz{n}"] = time.monotonic() - t
        if reading.checks_ok and reading.result is not None:
            outcome = "mrz"
            samaipateno = None
            if contract.document_type(reading.result) == "CI_BO":
                t = time.monotonic()
                try:
                    samaipateno = reader.read_birthplace(img)
                except Exception:  # noqa: BLE001
                    samaipateno = None
                stages["lugar"] = time.monotonic() - t
            payload = contract.from_mrz(reading.result, elapsed_ms=0, samaipateno=samaipateno)
            break
    if payload is None:
        t = time.monotonic()
        payload = reader.read_old_ci(images, time.monotonic() + budget_s, True)
        stages["carnet_antiguo"] = time.monotonic() - t
        outcome = "carnet_antiguo" if payload else "ninguno"
    return {
        "total": time.monotonic() - started,
        "outcome": outcome,
        "huella": fingerprint(payload),
        "etapas": stages,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta", nargs="?", default="samples")
    ap.add_argument("--out", default="")
    ap.add_argument("--comparar", default="")
    ap.add_argument("--hilos", type=int, default=2)
    ap.add_argument("--presupuesto", type=float, default=12.0)
    ap.add_argument("--max", type=int, default=0, help="limitar a N pares (0 = todos)")
    args = ap.parse_args()

    folder = Path(args.carpeta)
    fronts = sorted(folder.glob("*_0.jpg"))
    if not fronts:
        raise SystemExit(
            f"No hay pares *_0.jpg / *_1.jpg en '{folder}'.\n"
            "Con SAVE_FAILED_PHOTOS=true el servicio guarda en data\\fallidas SOLO las lecturas "
            "sin MRZ valida (carnets antiguos, fotos malas): escanee alguno y vuelva a correr. "
            "Tambien se puede indicar otra carpeta con pares de fotos."
        )
    if args.max:
        fronts = fronts[: args.max]
    reader = MrzReader(threads=args.hilos, budget_s=args.presupuesto)
    reader.warm_up()
    results: dict[str, dict] = {}
    for front in fronts:
        back = front.with_name(front.name.replace("_0.jpg", "_1.jpg"))
        images = [cv2.imread(str(p)) for p in (front, back) if p.exists()]
        key = front.name.replace("_0.jpg", "")
        results[key] = read_pair(reader, images, args.presupuesto)
        r = results[key]
        print(f"{key}  {r['total']:5.1f}s  {r['outcome']:<15} {r['huella']}", flush=True)

    totals = [r["total"] for r in results.values()]
    print(
        f"\n{len(results)} pares | mediana {statistics.median(totals):.1f}s | "
        f"media {statistics.mean(totals):.1f}s | maximo {max(totals):.1f}s | "
        f"suma {sum(totals):.0f}s"
    )
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")
    if args.comparar:
        base = json.loads(Path(args.comparar).read_text(encoding="utf-8"))
        same = sum(1 for k, r in results.items() if k in base and base[k]["huella"] == r["huella"])
        diff = [k for k, r in results.items() if k in base and base[k]["huella"] != r["huella"]]
        old_sum = sum(base[k]["total"] for k in results if k in base)
        print(
            f"Resultado igual en {same}/{len(results)} | distinto: {diff or 'ninguno'} | "
            f"tiempo {old_sum:.0f}s -> {sum(totals):.0f}s ({sum(totals) / old_sum - 1:+.0%})"
        )


if __name__ == "__main__":
    main()
