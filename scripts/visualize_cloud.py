#!/usr/bin/env python3
"""云模型可视化：散点图、隶属度曲线、参数映射、老化树。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import yaml

# 中文字体 fallback
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures" / "cloud"


def standard_cloud(cmin: float, cmax: float, he_k: float = 0.1):
    ex = (cmax + cmin) / 2.0
    en = (cmax - cmin) / 6.0
    he = he_k * en
    return ex, en, he


def forward_drops(ex, en, he, n=1200, seed=42):
    rng = np.random.default_rng(seed)
    en_p = np.abs(rng.normal(en, he, n)) + 1e-6
    x = rng.normal(ex, en_p)
    mu = np.exp(-((x - ex) ** 2) / (2 * en_p**2))
    return x, mu


def load_config(path: Path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def forward_joint_2d(
    ex1: float, en1: float, he1: float,
    ex2: float, en2: float, he2: float,
    n: int = 4000,
    seed: int = 42,
):
    """二维联合正态云：返回两维论域上的云滴坐标与联合确定度。"""
    rng = np.random.default_rng(seed)
    en1p = np.abs(rng.normal(en1, he1, n)) + 1e-6
    en2p = np.abs(rng.normal(en2, he2, n)) + 1e-6
    x = rng.normal(ex1, en1p)
    y = rng.normal(ex2, en2p)
    mux = np.exp(-((x - ex1) ** 2) / (2 * en1p ** 2))
    muy = np.exp(-((y - ex2) ** 2) / (2 * en2p ** 2))
    mu_joint = np.sqrt(mux * muy)
    return x, y, mu_joint, ex1, ex2, en1, en2


def _draw_joint_cloud_ax(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    mu_joint: np.ndarray,
    ex1: float,
    ex2: float,
    en1: float,
    en2: float,
    title: str,
):
    """云滴散点 + 概念中心红星 + 1En/2En 椭圆边界。"""
    sc = ax.scatter(
        x, y, c=mu_joint, s=7, alpha=0.55, cmap="viridis", vmin=0, vmax=1, edgecolors="none",
    )
    # 概念中心 (Ex1, Ex2)，位于云滴簇中心
    ax.scatter(
        [ex1], [ex2], marker="*", s=200, c="red", edgecolors="darkred", linewidths=0.6, zorder=6,
    )
    for scale, ls in [(1.0, "--"), (2.0, ":")]:
        ell = Ellipse(
            (ex1, ex2),
            width=2 * scale * en1,
            height=2 * scale * en2,
            fill=False,
            edgecolor="red",
            linestyle=ls,
            linewidth=1.2,
            zorder=5,
        )
        ax.add_patch(ell)

    pad_x = max(3.5 * en1, 1.0)
    pad_y = max(3.5 * en2, 0.5)
    ax.set_xlim(ex1 - pad_x, ex1 + pad_x)
    ax.set_ylim(ex2 - pad_y, ex2 + pad_y)
    ax.set_xlabel("Aging acceleration index (main)", fontsize=9)
    ax.set_ylabel("Individual variation index (residual)", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.2)
    return sc


def _save_joint_figure(fig, sc, out: Path, right_margin: float = 0.84):
    """预留右侧空间，colorbar 不与最右子图重叠。"""
    fig.subplots_adjust(left=0.06, right=right_margin, top=0.82, bottom=0.14, wspace=0.38)
    cax = fig.add_axes([right_margin + 0.025, 0.16, 0.015, 0.62])
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label(r"Joint certainty $\mu_{joint}$", fontsize=9)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_joint_cloud_2d(cfg: dict, out: Path):
    """二维联合云散点图（云滴围绕概念中心 Ex 分布）。"""
    meta = cfg["meta"]
    panels = [
        ("baseline_healthy", "Healthy baseline"),
        ("smoking_heavy", "Heavy smoking"),
        ("sun_exposure", "Chronic sun exposure"),
        ("smoking_sun_combined", "Smoking + sun (extreme)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5))
    sc = None
    for ax, (key, title) in zip(axes, panels):
        entry = cfg["lifestyles"][key]
        ex, en, he = standard_cloud(entry["cmin"], entry["cmax"], meta["he_k"])
        ex2, en2, he2 = en, he * 0.8, he * 0.5
        x, y, mu_joint, ex1, ey, en1, en2 = forward_joint_2d(
            ex, en, he, ex2, en2, he2, n=5000, seed=hash(key) % 99999,
        )
        sc = _draw_joint_cloud_ax(ax, x, y, mu_joint, ex1, ey, en1, en2, title)

    fig.suptitle(
        "Aging Multiverse: 2D Joint Cloud Model of Lifestyle Facial Aging\n"
        r"Color: $\mu_{joint}=\sqrt{\mu_x\cdot\mu_y}$  |  ★ concept center $(E_x,E_y)$  |  --- 1En  ··· 2En",
        fontsize=12,
    )
    if sc is not None:
        _save_joint_figure(fig, sc, out, right_margin=0.86)


def plot_joint_cloud_comparison(cfg: dict, out: Path):
    """三面板对比：健康 / 单因素 / 双因素叠加。"""
    meta = cfg["meta"]
    panels = [
        ("baseline_healthy", "Baseline (healthy)"),
        ("smoking_heavy", "Single factor (smoking)"),
        ("smoking_sun_combined", "Combined factor (smoking+sun)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    sc = None
    for ax, (key, title) in zip(axes, panels):
        entry = cfg["lifestyles"][key]
        ex, en, he = standard_cloud(entry["cmin"], entry["cmax"], meta["he_k"])
        ex2, en2, he2 = en, he * 0.8, he * 0.5
        x, y, mu_joint, ex1, ey, en1, en2 = forward_joint_2d(
            ex, en, he, ex2, en2, he2, n=6000, seed=hash(key) % 99999,
        )
        sc = _draw_joint_cloud_ax(ax, x, y, mu_joint, ex1, ey, en1, en2, title)

    fig.suptitle(
        "2D Joint Cloud — Lifestyle Aging Concept Comparison\n"
        r"$\mu_{joint}=\sqrt{\mu_x\cdot\mu_y}$ (geometric mean)",
        fontsize=12,
    )
    if sc is not None:
        _save_joint_figure(fig, sc, out, right_margin=0.84)


def plot_cloud_scatter(cfg: dict, out: Path):
    meta = cfg["meta"]
    lifestyles = cfg["lifestyles"]
    colors = plt.cm.tab10(np.linspace(0, 1, len(lifestyles)))

    fig, ax = plt.subplots(figsize=(12, 7))
    for (key, entry), color in zip(lifestyles.items(), colors):
        ex, en, he = standard_cloud(entry["cmin"], entry["cmax"], meta["he_k"])
        x, mu = forward_drops(ex, en, he, n=800, seed=hash(key) % 10000)
        ax.scatter(x, mu, s=8, alpha=0.35, c=[color], edgecolors="none")
        ax.scatter([ex], [1.0], s=120, c=[color], marker="*", zorder=5,
                   label=f"{entry['label_en']} (Ex={ex:.1f}, En={en:.2f}, He={he:.2f})")

    ax.set_xlabel("Facial Aging Acceleration Index (0-100)", fontsize=12)
    ax.set_ylabel("Certainty μ(x)", fontsize=12)
    ax.set_title("Cloud Model Droplets — Lifestyle Facial Aging Concepts", fontsize=14)
    ax.set_xlim(-5, 105)
    ax.set_ylim(-0.05, 1.15)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_membership(cfg: dict, out: Path):
    meta = cfg["meta"]
    x = np.linspace(0, 100, 400)
    fig, ax = plt.subplots(figsize=(11, 6))
    for key, entry in cfg["lifestyles"].items():
        ex, en, he = standard_cloud(entry["cmin"], entry["cmax"], meta["he_k"])
        mu = np.exp(-((x - ex) ** 2) / (2 * max(en, 1e-6) ** 2))
        ax.plot(x, mu, lw=2, label=f"{entry.get('label_en', entry['label'])} (RR~{entry['rr']})")
    ax.set_xlabel("Aging Acceleration Index", fontsize=12)
    ax.set_ylabel("Membership μ(x)", fontsize=12)
    ax.set_title("Membership Curves — Literature-derived Cloud Models", fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_param_mapping(cfg: dict, out: Path, target_age=60, input_age=24):
    meta = cfg["meta"]
    keys, labels, edit_w, guidance, inject = [], [], [], [], []
    for key, entry in cfg["lifestyles"].items():
        ex, en, he = standard_cloud(entry["cmin"], entry["cmax"], meta["he_k"])
        age_base = (target_age - input_age) / 40.0
        scale = ex / meta["ref_ex"]
        ew = np.clip(age_base * scale, 0.15, 1.2)
        gs = np.clip(0.3 + 0.4 * (1 - he / meta["ref_he"]), 0.25, 0.75)
        inj = int(round(np.clip(2 + en / meta["ref_en"] * 6, 2, 12)))
        keys.append(key)
        labels.append(entry.get("label_en", entry["label"]))
        edit_w.append(ew)
        guidance.append(gs)
        inject.append(inj)

    x_pos = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x_pos - width, edit_w, width, label="edit_weight", color="#4C72B0")
    ax.bar(x_pos, guidance, width, label="guidance_strength", color="#55A868")
    ax.bar(x_pos + width, np.array(inject) / 12.0, width, label="inject_step (norm)", color="#C44E52")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Mapped Control Value")
    ax.set_title(f"Cloud → SAR Parameter Mapping (age {input_age}→{target_age})", fontsize=13)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_rr_vs_ex(cfg: dict, out: Path):
    meta = cfg["meta"]
    rrs, exs, labels = [], [], []
    for entry in cfg["lifestyles"].values():
        ex, _, _ = standard_cloud(entry["cmin"], entry["cmax"], meta["he_k"])
        rrs.append(entry["rr"])
        exs.append(ex)
        labels.append(entry.get("label_en", entry["label"]))

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(rrs, exs, s=150, c="#E45756", edgecolors="k", zorder=3)
    for rr, ex, lb in zip(rrs, exs, labels):
        ax.annotate(lb, (rr, ex), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("Literature RR / OR (log scale)", fontsize=12)
    ax.set_ylabel("Cloud Expectation Ex (Aging Index)", fontsize=12)
    ax.set_xscale("log")
    ax.set_title("Epidemiology RR → Cloud Ex (Derivation Chain)", fontsize=13)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_aging_tree(output_dir: Path, manifest_path: Path, out: Path):
    if not manifest_path.exists():
        print(f"Skip aging tree: no manifest at {manifest_path}")
        return

    with open(manifest_path, encoding="utf-8") as f:
        runs = json.load(f)

    n = len(runs)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.5 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = np.atleast_1d(axes).flatten()

    for i, run in enumerate(runs):
        ax = axes[i]
        img_path = Path(run.get("output_image", ""))
        if img_path.exists():
            img = plt.imread(img_path)
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, "Pending\nGPU run", ha="center", va="center", fontsize=12)
            ax.set_facecolor("#f0f0f0")
        ax.set_title(
            f"{run.get('label_en', run.get('label', run['lifestyle_key']))}\nEx={run['cloud']['Ex']:.1f}  ew={run['edit_weight']:.2f}",
            fontsize=9,
        )
        ax.axis("off")

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Aging Multiverse Tree — Cloud-driven Lifestyle Branches", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "lifestyle_factors.yaml"))
    parser.add_argument("--out_dir", default=str(FIG_DIR))
    parser.add_argument("--manifest", default=str(ROOT / "output" / "cloud" / "manifest.json"))
    parser.add_argument("--target_age", type=int, default=60)
    parser.add_argument("--input_age", type=int, default=24)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(Path(args.config))

    plot_cloud_scatter(cfg, out_dir / "01_cloud_droplets_scatter.png")
    plot_joint_cloud_2d(cfg, out_dir / "06_joint_cloud_2d_lifestyles.png")
    plot_joint_cloud_comparison(cfg, out_dir / "07_joint_cloud_comparison.png")
    plot_membership(cfg, out_dir / "02_membership_curves.png")
    plot_param_mapping(cfg, out_dir / "03_param_mapping.png", args.target_age, args.input_age)
    plot_rr_vs_ex(cfg, out_dir / "04_rr_vs_ex_derivation.png")
    plot_aging_tree(Path(args.out_dir), Path(args.manifest), out_dir / "05_aging_tree.png")


if __name__ == "__main__":
    main()
