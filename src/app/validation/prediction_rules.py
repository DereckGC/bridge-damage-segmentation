"""Reglas de validación de las acciones que USAN el modelo entrenado: evaluate y predict."""
from pathlib import Path

from app.validation.base import BaseValidator
from utils.constants import SPLITS
from utils.files import count_files, has_images, list_images


class PredictionRules(BaseValidator):
    def _validate_evaluate(self, p: dict) -> dict:
        cfg = self._load_config(p["config"], ["paths.processed", "paths.models"])
        self._choice(p["split"], "--split", ("test", "val"))
        if p["max_images"] is not None:
            self._int_at_least(p["max_images"], "--max-images", 1)
        if cfg:
            p["checkpoint"] = self._resolve_checkpoint(cfg, p["checkpoint"])
            masks = Path(cfg["paths"]["processed"]) / p["split"] / "masks"
            if p["split"] in ("test", "val") and not count_files(masks, ".npz"):
                self._error(f"No hay máscaras en {masks}. Genéralas primero (opción 3 del menú).")
        self._check_torch(allow_cpu=True)   # definido en TrainingRules; evaluar en CPU es posible
        p["cfg"] = cfg
        return p

    def _validate_predict(self, p: dict) -> dict:
        cfg = self._load_config(p["config"], ["paths.processed", "paths.models"])
        self._int_at_least(p["n"], "--n", 1)
        if cfg:
            p["checkpoint"] = self._resolve_checkpoint(cfg, p["checkpoint"])
            src = p["source"]
            folder = Path(cfg["paths"]["processed"]) / src / "images" if src in SPLITS else Path(src)
            if not has_images(folder):
                self._error(f"--source: no hay fotos en '{folder}'. Usa test, val o una carpeta con fotos "
                            f"(p. ej. inputs/sin_anotar).")
            elif p["name"] and not any(f == p["name"] or Path(f).stem == p["name"] for f in list_images(folder)):
                self._error(f"--name: no existe la foto '{p['name']}' en {folder}.")
        self._check_torch(allow_cpu=True)
        p["cfg"] = cfg
        return p

    def _resolve_checkpoint(self, cfg: dict, checkpoint: str | None) -> str:
        """El modelo a usar: el indicado, o best.pt de paths.models."""
        path = Path(checkpoint) if checkpoint else Path(cfg["paths"]["models"]) / "best.pt"
        if not path.is_file():
            self._error(f"No existe el modelo {path}. Entrena primero (opción 5 del menú) "
                        f"o indica otro con --checkpoint.")
        return str(path)
