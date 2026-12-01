"""Piezas compartidas por evaluate.py y predict.py: cargar el modelo, preparar las fotos igual que
en validación y convertir probabilidades en máscaras limpias."""
from pathlib import Path

import cv2
import numpy as np
import torch

from modeling.model import load_trained_model
from training.augmentations import build_eval_transforms

_NORMALIZE = build_eval_transforms()   # solo normalización ImageNet, igual que val/test


def get_device() -> torch.device:
    """GPU si hay; si no, CPU (predecir en CPU funciona, solo es más lento)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    print("AVISO: no se detecta una GPU; se usará la CPU (funciona, pero es bastante más lento).")
    return torch.device("cpu")


def load_model(checkpoint: str | Path, device: torch.device):
    """Carga el modelo entrenado. Devuelve (modelo, contenido del checkpoint, descripción para mostrar)."""
    model, ckpt = load_trained_model(checkpoint, device)
    info = f"{checkpoint}"
    if "epoch" in ckpt:
        info += f"  (época {ckpt['epoch']}"
        info += f", val mIoU {ckpt['val_miou']:.4f})" if "val_miou" in ckpt else ")"
    return model, ckpt, info


def to_model_input(img: np.ndarray) -> torch.Tensor:
    """Foto RGB (H, W, 3) uint8 -> tensor normalizado (3, H, W), exactamente como en val/test."""
    x = _NORMALIZE(image=img)["image"]
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()


def probs_to_mask(probs: torch.Tensor, threshold: float, min_area: int = 0) -> np.ndarray:
    """Probabilidades (C, H, W) -> máscara bool (C, H, W).

    threshold: desde qué probabilidad un píxel cuenta como "sí hay esta clase" (p. ej. 0.5).
    min_area:  borra las manchas de cada clase con menos píxeles que esto (ruido suelto). 0 = no borrar.
    """
    mask = (probs >= threshold).numpy() if isinstance(probs, torch.Tensor) else probs >= threshold
    if min_area > 0:
        for c in range(mask.shape[0]):
            if not mask[c].any():
                continue
            _, labels, stats, _ = cv2.connectedComponentsWithStats(mask[c].astype(np.uint8), connectivity=8)
            small = np.where(stats[1:, cv2.CC_STAT_AREA] < min_area)[0] + 1   # la 0 es el fondo
            if len(small):
                mask[c][np.isin(labels, small)] = False
    return mask
