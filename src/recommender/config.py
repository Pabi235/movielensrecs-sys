"""Configuration loading, flattening, and reproducibility utilities."""

from pathlib import Path
from typing import Any, Dict, Union
import numpy as np
import torch

try:
    import yaml
except ImportError:
    yaml = None


def get_device() -> torch.device:
    """Selects the best available device: CUDA (Colab/Linux GPU) -> MPS (Apple Silicon) -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Sets random seeds across PyTorch and NumPy for reproducible experiments."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    np.random.seed(seed)


def _simple_yaml_parse(text: str) -> Dict[str, Any]:
    """Fallback parser for simple 2-level YAML files if PyYAML is unavailable."""
    result: Dict[str, Any] = {}
    current_section: Dict[str, Any] = result
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        key, _, val = line.strip().partition(":")
        key = key.strip()
        val = val.strip()
        if indent == 0 and not val:
            current_section = {}
            result[key] = current_section
        else:
            target = result if indent == 0 else current_section
            if val.startswith("[") and val.endswith("]"):
                items = [x.strip() for x in val[1:-1].split(",") if x.strip()]
                parsed_items = []
                for x in items:
                    if (x.startswith('"') and x.endswith('"')) or (
                        x.startswith("'") and x.endswith("'")
                    ):
                        parsed_items.append(x[1:-1])
                    elif x.isdigit():
                        parsed_items.append(int(x))
                    else:
                        try:
                            parsed_items.append(float(x))
                        except ValueError:
                            parsed_items.append(x)
                target[key] = parsed_items
            elif val.lower() in ("null", "none", "~"):
                target[key] = None
            elif val.lower() in ("true", "false"):
                target[key] = val.lower() == "true"
            elif (val.startswith('"') and val.endswith('"')) or (
                val.startswith("'") and val.endswith("'")
            ):
                target[key] = val[1:-1]
            else:
                try:
                    target[key] = int(val)
                except ValueError:
                    try:
                        target[key] = float(val)
                    except ValueError:
                        target[key] = val
    return result


def flatten_config(nested_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Converts a nested YAML config dictionary into the flat dictionary format
    accepted by ModelTrainer, preprocessing, and model builders, while preserving
    namespaced `wandb_*` keys.
    """
    flat: Dict[str, Any] = {}
    for k, v in nested_cfg.items():
        if isinstance(v, dict):
            for sub_k, sub_v in v.items():
                if k == "wandb":
                    flat[f"wandb_{sub_k}"] = sub_v
                else:
                    flat[sub_k] = sub_v
        else:
            flat[k] = v

    # Normalize aliases between YAML sections and trainer keys
    if "ks" in flat and "eval_ks" not in flat:
        flat["eval_ks"] = flat["ks"]
    if "user_batch_size" in flat and "eval_user_batch_size" not in flat:
        flat["eval_user_batch_size"] = flat["user_batch_size"]
    if "smoothing_alpha" in flat and "sampling_smoothing_alpha" not in flat:
        flat["sampling_smoothing_alpha"] = flat["smoothing_alpha"]
    if "type" in nested_cfg.get("loss", {}) and "loss_type" not in flat:
        flat["loss_type"] = nested_cfg["loss"]["type"]

    for path_key in ("ratings_csv_path", "movies_csv_path", "artifacts_dir"):
        if path_key in flat and not isinstance(flat[path_key], Path):
            flat[path_key] = Path(flat[path_key])

    return flat


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Loads a YAML configuration file and returns a flat-accessible dictionary."""
    path = Path(config_path)
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        raw = yaml.safe_load(text)
    else:
        raw = _simple_yaml_parse(text)
    flat = flatten_config(raw)
    if "artifacts_dir" in flat:
        flat["artifacts_dir"].mkdir(parents=True, exist_ok=True)
    return flat
