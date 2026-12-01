"""Detectar daños en fotos con el modelo entrenado y dibujar el resultado.

Dos tipos de origen (--source):
    val / test / train   fotos de data/processed CON anotación:  foto | anotación real | predicción
    una carpeta          fotos nuevas (p. ej. inputs/sin_anotar): foto | predicción

Cada foto se lleva a la misma escala del entrenamiento (data.long_side), se predice completa con
ventana deslizante y se limpia con predict.threshold y predict.min_area del config.

Resultado en <paths.outputs>/predictions/<origen>/:
    <foto>_pred.jpg   las imágenes para revisar a ojo
    resumen.csv       por foto, qué daños se detectaron y qué % del área de la foto ocupan

Uso: opción 7 del menú (python src/main.py) o python src/main.py predict --source test --n 10
"""
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from core.classes import CLASSES, COLORS
from modeling.inference import sliding_window_probs
from prediction.common import get_device, load_model, probs_to_mask, to_model_input
from utils.constants import SPLITS
from utils.drawing import add_title, overlay_mask, side_by_side
from utils.files import ensure_dirs, list_images
from utils.images import read_image_rgb, resize_long_side, save_image
from utils.masks import load_mask


def _choose(files: list[str], n: int, name: str | None) -> list[str]:
    """Una foto concreta (por nombre, con o sin extensión) o n al azar con semilla fija."""
    if name:
        return [f for f in files if f == name or Path(f).stem == name][:1]
    return random.Random(0).sample(files, min(n, len(files)))


def run(cfg: dict, source: str = "test", n: int = 10, name: str | None = None,
        checkpoint: str | None = None) -> None:
    """Punto de entrada: lo llama el orquestador. `checkpoint` ya viene resuelto por el validador."""
    device = get_device()
    model, ckpt, info = load_model(checkpoint, device)
    tile, long_side = ckpt["cfg"]["data"]["crop"], ckpt["cfg"]["data"]["long_side"]
    opts = cfg.get("predict", {})
    threshold, min_area = opts.get("threshold", 0.5), opts.get("min_area", 0)

    annotated = source in SPLITS
    if annotated:   # fotos ya procesadas (misma escala del entrenamiento) y con su máscara real
        base = Path(cfg["paths"]["processed"]) / source
        folder, out_name = base / "images", source
        files = [f for f in list_images(folder) if (base / "masks" / f"{Path(f).stem}.npz").is_file()]
    else:           # fotos nuevas, de cualquier tamaño
        folder = Path(source)
        out_name, files = folder.name, list_images(folder)

    chosen = _choose(files, n, name)
    out_dir = Path(cfg["paths"].get("outputs", "outputs")) / "predictions" / out_name
    ensure_dirs(out_dir)
    print(f"Modelo: {info}")
    print(f"Fotos: {len(chosen)} de {folder} | umbral {threshold} | área mínima {min_area} px | "
          f"dispositivo: {device}\n")

    rows = []
    for f in chosen:
        stem = Path(f).stem
        if annotated:
            img = read_image_rgb(folder / f)
            real = load_mask(base / "masks" / f"{stem}.npz")
        else:
            img = np.array(ImageOps.exif_transpose(Image.open(folder / f)).convert("RGB"))  # respeta el giro del celular
            img, _ = resize_long_side(img, long_side)                                        # misma escala que al entrenar
            real = None

        probs = sliding_window_probs(model, to_model_input(img), tile=tile, device=device,
                                     amp=device.type == "cuda")
        pred = probs_to_mask(probs, threshold, min_area)

        panels = [add_title(img, "Foto")]
        if real is not None:
            panels.append(add_title(overlay_mask(img, real, COLORS, CLASSES), "Anotacion (real)"))
        panels.append(add_title(overlay_mask(img, pred, COLORS, CLASSES), "Prediccion del modelo"))
        path = out_dir / f"{stem}_pred.jpg"
        save_image(path, side_by_side(*panels))

        area = pred.shape[1] * pred.shape[2]
        found = [(CLASSES[c], 100 * pred[c].sum() / area) for c in range(pred.shape[0]) if pred[c].any()]
        rows += [[stem, cls, f"{pct:.3f}"] for cls, pct in found] or [[stem, "(sin daños detectados)", "0"]]
        line = f"{path.name}  ->  predicción: {', '.join(f'{c} {p:.1f}%' for c, p in found) or 'sin daños detectados'}"
        if real is not None:
            real_names = [CLASSES[c] for c in range(real.shape[0]) if real[c].any()]
            line += f"  |  anotación: {', '.join(real_names) or 'sin daños'}"
        print(line)

    summary = out_dir / "resumen.csv"
    with open(summary, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["foto", "clase", "porcentaje_area"])
        w.writerows(rows)
    print(f"\nImágenes en {out_dir}  |  resumen (% del área de cada daño) en {summary}")
