"""生活方式云模型 → 编辑参数与 prompt。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cloud.cloud_model import forward_cloud_drops, standard_cloud_params

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "lifestyle_factors.yaml"


def load_lifestyle_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _cloud_from_entry(entry: dict[str, Any], meta: dict[str, Any]) -> dict[str, float]:
    ex, en, he = standard_cloud_params(entry["cmin"], entry["cmax"], meta.get("he_k", 0.1))
    return {"Ex": ex, "En": en, "He": he}


def map_cloud_to_edit_params(
    cloud: dict[str, float],
    meta: dict[str, Any],
    target_age: int,
    input_age: int,
    age_low: int = 30,
    age_high: int = 70,
    droplet_x: float | None = None,
) -> dict[str, float | int]:
    """云参数映射到 SAR 控制量。"""
    age_base = (target_age - input_age) / max(age_high - age_low, 1)
    ref_ex = meta.get("ref_ex", 57.5)
    ref_he = meta.get("ref_he", 0.42)
    ref_en = meta.get("ref_en", 4.17)

    intensity = droplet_x if droplet_x is not None else cloud["Ex"]
    scale = intensity / ref_ex
    raw_weight = age_base * scale
    if raw_weight < 0:
        edit_weight = float(np_clip(raw_weight, -1.2, -0.15))
    else:
        edit_weight = float(np_clip(raw_weight, 0.15, 1.2))

    guidance_strength = float(np_clip(0.3 + 0.4 * (1.0 - cloud["He"] / ref_he), 0.25, 0.75))
    inject_step = int(round(np_clip(2 + cloud["En"] / ref_en * 6, 2, 12)))

    return {
        "edit_weight": edit_weight,
        "guidance_strength": guidance_strength,
        "inject_step": inject_step,
        "intensity_index": float(intensity),
    }


def np_clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def build_target_prompt(entry: dict[str, Any], template: str, target_age: int) -> str:
    return template.format(age=target_age, prompt_keywords=entry["prompt_keywords"])


def resolve_lifestyle_run(
    lifestyle_key: str,
    target_age: int,
    input_age: int,
    droplet_index: int = 0,
    config_path: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    cfg = load_lifestyle_config(config_path)
    meta = cfg["meta"]
    entry = cfg["lifestyles"][lifestyle_key]
    cloud = _cloud_from_entry(entry, meta)

    x_drops, _ = forward_cloud_drops(cloud["Ex"], cloud["En"], cloud["He"], n=200, seed=seed)
    droplet_x = float(np.sort(x_drops)[droplet_index % len(x_drops)])

    edit = map_cloud_to_edit_params(
        cloud, meta, target_age, input_age, droplet_x=droplet_x
    )
    prompt = build_target_prompt(entry, cfg["prompt_template"], target_age)

    return {
        "lifestyle_key": lifestyle_key,
        "label": entry["label"],
        "label_en": entry.get("label_en", entry["label"]),
        "literature": entry["literature"],
        "rr": entry["rr"],
        "cloud": cloud,
        "droplet_index": droplet_index,
        "droplet_x": droplet_x,
        "target_prompt": prompt,
        **edit,
    }


def save_run_manifest(runs: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(runs, f, ensure_ascii=False, indent=2)
