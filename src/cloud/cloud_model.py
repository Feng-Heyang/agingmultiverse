"""正态云模型 — 正向云发生器与标准云参数计算。"""

from __future__ import annotations

import numpy as np


def standard_cloud_params(cmin: float, cmax: float, he_k: float = 0.1) -> tuple[float, float, float]:
    """标准云: Ex=(Cmax+Cmin)/2, En=(Cmax-Cmin)/6, He=k*En (PMC6170556)."""
    ex = (cmax + cmin) / 2.0
    en = (cmax - cmin) / 6.0
    he = he_k * en
    return ex, en, he


def membership(x: np.ndarray, ex: float, en: float) -> np.ndarray:
    """正态云隶属度 (En' 取 En 的期望形式)."""
    en = max(en, 1e-6)
    return np.exp(-((x - ex) ** 2) / (2.0 * en**2))


def forward_cloud_drops(
    ex: float,
    en: float,
    he: float,
    n: int = 1500,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """正向云发生器: 返回 (x, mu) 云滴集合 (Li Deyi 正态云算法)."""
    rng = np.random.default_rng(seed)
    en_prime = rng.normal(en, he, n)
    en_prime = np.abs(en_prime) + 1e-6
    x = rng.normal(ex, en_prime)
    mu = np.exp(-((x - ex) ** 2) / (2.0 * en_prime**2))
    return x, mu
