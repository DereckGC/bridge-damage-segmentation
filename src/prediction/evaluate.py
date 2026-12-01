"""Evaluar un modelo entrenado: IoU de cada clase y mIoU en un grupo con anotaciones.

    test   la NOTA FINAL que se reporta. Úsala una vez, cuando ya no vayas a cambiar el modelo:
           si se usa para decidir ajustes, deja de ser una medida honesta.
    val    para comparar (es el grupo con el que el entrenamiento eligió best.pt).

Mide igual que la validación del entrenamiento (fotos completas, ventana deslizante, umbral de
predict.threshold) para que los números sean comparables.

Resultado: <paths.outputs>/evaluation/<grupo>_iou.csv  (clase, IoU, TP, FP, FN y la fila mIoU)

Uso: opción 6 del menú (python src/main.py) o python src/main.py evaluate [--split test]
"""
import csv
from pathlib import Path

import numpy as np

from core.classes import CLASSES
from prediction.common import get_device, load_model
from training.dataset import BridgeDamageDataset
from training.trainer import evaluate as evaluate_split, print_iou_table
from utils.files import ensure_dirs


def run(cfg: dict, split: str = "test", checkpoint: str | None = None, max_images: int | None = None) -> None:
    """Punto de entrada: lo llama el orquestador. `checkpoint` ya viene resuelto por el validador."""
    device = get_device()
    model, ckpt, info = load_model(checkpoint, device)
    tile = ckpt["cfg"]["data"]["crop"]                      # el tamaño con el que se entrenó el modelo
    threshold = cfg.get("predict", {}).get("threshold", 0.5)
    dataset = BridgeDamageDataset(cfg["paths"]["processed"], split)
    n = len(dataset) if not max_images else min(max_images, len(dataset))
    print(f"Modelo: {info}")
    print(f"Grupo: {split} ({n} de {len(dataset)} fotos) | umbral {threshold} | dispositivo: {device}")

    metric = evaluate_split(model, dataset, tile, device, use_amp=device.type == "cuda",
                            max_images=max_images, threshold=threshold)
    per_class, miou = metric.per_class(), metric.mean()
    print_iou_table(per_class, f"Resultado en {split}")

    out_dir = Path(cfg["paths"].get("outputs", "outputs")) / "evaluation"
    ensure_dirs(out_dir)
    partial = n < len(dataset)
    path = out_dir / f"{split}_iou{'_parcial' if partial else ''}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clase", "iou", "tp", "fp", "fn"])
        for name, iou, tp, fp, fn in zip(CLASSES, per_class, metric.tp, metric.fp, metric.fn):
            w.writerow([name, "" if np.isnan(iou) else f"{iou:.4f}", int(tp), int(fp), int(fn)])
        w.writerow(["mIoU", f"{miou:.4f}", "", "", ""])
    print(f"\nTabla guardada en {path}")

    if partial:
        print(f"AVISO: se evaluaron solo {n} fotos: sirve para probar, no es la nota final.")
    elif split == "test" and "val_miou" in ckpt:
        gap = ckpt["val_miou"] - miou
        print(f"Comparación: val {ckpt['val_miou']:.4f}  |  test {miou:.4f}  (diferencia {gap:+.4f})")
        print("Una diferencia pequeña indica que el modelo generaliza: rinde igual con fotos que no vio.")
