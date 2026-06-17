# 云模型驱动老化 Multiverse — 技术说明文档

本文档介绍本仓库中**云模型（Cloud Model）**相关模块的产出物、可视化图表、参数体系，以及相对原始 Aging Multiverse 方法的扩展。  
范围涵盖 `output/cloud/`（不含 `23_male` 子目录）、`figures/cloud/` 及配套代码与配置。

---

## 1. 系统概览

云模型层位于「流行病学知识」与「扩散模型 SAR 编辑」之间，构成如下流水线：

```
流行病学文献 (RR/OR)
    ↓
生活方式论域 [cmin, cmax]          ← config/lifestyle_factors.yaml
    ↓
标准云三参数 (Ex, En, He)          ← src/cloud/cloud_model.py
    ↓
正向云发生器 → 云滴 x              ← Multiverse 分支采样
    ↓
SAR 控制量 + 目标 prompt           ← src/cloud/lifestyle.py
    ↓
FLUX 扩散编辑（attention 注入）     ← src/edit.py, src/flux/modules/layers.py
    ↓
分支图像 + manifest 记录
```

**核心思想**：老化不是单一路径，而是受生活方式影响的「多宇宙」分支。云模型把离散的医学概念（吸烟、日晒等）转化为连续的、可采样的、可注入扩散模型的控制信号。

---

## 2. 已生成内容：`output/cloud/`

> 以下不含 `output/cloud/23_male/`（该目录为另一组实验，尚未完整跑通）。

### 2.1 推理图像

由 `run_cloud_pipeline.sh quick` 生成，输入为 `assets/24.0_male.png`（24 岁男性），目标年龄 60 岁，每种生活方式取 `droplet_index=0`：

| 文件 | 生活方式 | 文献 RR/OR | 云参数 (Ex / En / He) | 映射控制量 |
|------|----------|------------|------------------------|------------|
| `baseline_healthy_d0_age60.jpg` | 健康对照 | ~1.0 | 7.5 / 2.5 / 0.25 | ew=0.15, gs=0.46, inject=6 |
| `smoking_heavy_d0_age60.jpg` | 重度吸烟 | 3.21 | 57.5 / 4.17 / 0.42 | ew=0.72, gs=0.30, inject=8 |
| `sun_exposure_d0_age60.jpg` | 长期日晒 | 2.65 | 45.0 / 3.33 / 0.33 | ew=0.56, gs=0.38, inject=7 |
| `smoking_sun_combined_d0_age60.jpg` | 吸烟+日晒叠加 | 11.4 | 85.0 / 3.33 / 0.33 | ew=1.19, gs=0.38, inject=7 |

缩写说明：
- **ew** = `edit_weight`（老化方向注入强度）
- **gs** = `guidance_strength`（inversion 特征引导强度）
- **inject** = `inject_step`（开启 SAR 注入的去噪步数）

视觉含义：同一张年轻面孔，在不同生活方式概念下「老化到 60 岁」时，皱纹深度、肤色、色斑等呈现系统性差异——健康最轻，吸烟+日晒叠加最重。

### 2.2 `manifest.json`

路径：`output/cloud/manifest.json`

每次推理的完整元数据，字段包括：

| 字段 | 含义 |
|------|------|
| `lifestyle_key` | 配置键名 |
| `label` / `label_en` | 中英文标签 |
| `literature` | 文献来源说明 |
| `rr` | 相对风险或比值比 |
| `cloud` | `{Ex, En, He}` 三参数 |
| `droplet_index` | 云滴分支索引 |
| `droplet_x` | 本次采样到的云滴横坐标（强度指数） |
| `target_prompt` | 自动生成的目标描述 |
| `edit_weight` / `guidance_strength` / `inject_step` | 映射后的 SAR 参数 |
| `intensity_index` | 与 `droplet_x` 一致，参与强度计算 |
| `output_image` | 输出图像路径 |

该文件同时被 `scripts/visualize_cloud.py` 用于生成老化树图（`05_aging_tree.png`）。

---

## 3. 可视化图表：`figures/cloud/`

由 `python scripts/visualize_cloud.py` 生成，读取 `config/lifestyle_factors.yaml`，部分图表还读取 `output/cloud/manifest.json`。

### `01_cloud_droplets_scatter.png` — 一维云滴散点图

- **横轴**：面部老化加速指数（0–100）
- **纵轴**：确定度 μ(x)
- **内容**：每种生活方式 800 个云滴 + 红星标记概念中心 Ex
- **用途**：展示各生活方式在论域上的位置、分散程度与概念中心

### `02_membership_curves.png` — 隶属度曲线

- 公式：μ(x) = exp(−(x−Ex)² / 2En²)
- **用途**：对比 6 种生活方式的概念边界；RR 高的因素曲线峰值更靠右、部分更宽

### `03_param_mapping.png` — 云 → SAR 参数映射

- 柱状图对比 `edit_weight`、`guidance_strength`、`inject_step`（归一化）
- 默认假设年龄 24→60
- **用途**：可视化「云参数如何变成扩散模型旋钮」

### `04_rr_vs_ex_derivation.png` — 流行病学 RR → 云期望 Ex

- 横轴：文献 RR/OR（对数坐标）
- 纵轴：云期望 Ex
- **用途**：展示推导链——风险比越高，概念中心越靠右（老化加速越强）

### `05_aging_tree.png` — 老化树（Multiverse 结果墙）

- 读取 `manifest.json`，网格展示各分支生成图
- 标题含生活方式、Ex、edit_weight
- **用途**：一张图对比所有云分支的视觉效果

### `06_joint_cloud_2d_lifestyles.png` — 二维联合云（四面板）

- 四列：健康对照 / 重度吸烟 / 长期日晒 / 吸烟+日晒
- 横轴：主老化加速指数；纵轴：个体变异指数（残差维）
- 颜色：联合确定度 μ_joint = √(μ_x · μ_y)
- 红星：概念中心；红虚线/点线：1En、2En 椭圆
- **用途**：将一维概念扩展到二维不确定性空间，体现分支采样几何

### `07_joint_cloud_comparison.png` — 二维联合云三对比

- 三面板：健康 / 单因素（吸烟）/ 双因素叠加（吸烟+日晒）
- **用途**：强调风险因子叠加时，云滴簇整体向高老化指数迁移且分布更散

---

## 4. 云模型三参数

基于李德毅**正态云模型**，由论域 `[cmin, cmax]` 经标准云公式计算（`src/cloud/cloud_model.py`）：

| 参数 | 名称 | 计算公式 | 含义 |
|------|------|----------|------|
| **Ex** | 期望 | (cmax + cmin) / 2 | 概念中心，老化加速程度 |
| **En** | 熵 | (cmax − cmin) / 6 | 概念模糊度，边界宽窄 |
| **He** | 超熵 | he_k × En（默认 he_k=0.1） | 熵本身的不确定性 |

正向云发生器（`forward_cloud_drops`）每次采样时：

1. 先采样 En′ ~ N(En, He)
2. 再采样云滴 x ~ N(Ex, En′)
3. 计算确定度 μ(x)

`droplet_index` 从排序后的云滴集合中取第 k 个，作为该分支的**实例化强度** `droplet_x`。

---

## 5. 云参数 → 扩散编辑参数

映射逻辑见 `src/cloud/lifestyle.py` 中 `map_cloud_to_edit_params`：

```python
age_base   = (target_age - input_age) / (age_high - age_low)
edit_weight       = clip(age_base × (droplet_x / ref_Ex), 0.15, 1.2)
guidance_strength = clip(0.3 + 0.4 × (1 - He / ref_He), 0.25, 0.75)
inject_step       = round(clip(2 + En / ref_En × 6, 2, 12))
```

| 云参数 | 映射目标 | 调大时的效果 |
|--------|----------|--------------|
| Ex / 云滴 x | `edit_weight` | 老化方向注入更强，皱纹更重 |
| En | `inject_step` | 更多去噪步开启 SAR 注入 |
| He | `guidance_strength` | 超熵越大 → 引导越弱、注入越「柔和」 |

参考值（`config/lifestyle_factors.yaml` → `meta`）：
- `ref_ex: 57.5`（重度吸烟 Ex）
- `ref_en: 4.17`
- `ref_he: 0.42`

---

## 6. SAR 注入机制（代码落点）

云映射参数最终进入 `src/flux/modules/layers.py` 的 attention 编辑逻辑：

- **`inject_step`**：在 `src/flux/sampling.py` 中构造 `inject_list`，控制前 N 步是否执行注入
- **`edit_weight`**：缩放预计算 aging direction 的 K/V 偏移量
- **`guidance_strength`**：控制 inversion 特征与当前去噪特征的 cross-attention 混合比例

同时，`target_prompt` 由 YAML 模板自动生成，提供**语义层**的老化描述（皱纹、肤色、色斑等关键词）。

形成**双通道控制**：
- 语义通道：prompt 引导「看起来什么样」
- 几何通道：SAR 注入引导「注意力空间里老多少」

---

## 7. 相对原始 Aging Multiverse 的变化

| 维度 | 原始方法 | 加入云模型后 |
|------|----------|--------------|
| 驱动因素 | 仅年龄差 | 年龄差 × 生活方式风险概念 |
| 老化强度 | `edit_weight ≈ age_base` | `edit_weight = age_base × (droplet_x / ref_Ex)` |
| 注入步数 | 手动 `--inject` | 由 En 自动映射 |
| 引导强度 | 固定 0.5 | 由 He 自动映射 |
| 目标描述 | 手动 `--target_prompt` | YAML 模板 + 文献关键词 |
| 分支生成 | 单次 | 云滴采样 → 多 droplet 分支 |
| 可追溯性 | 无系统记录 | `manifest.json` 完整存档 |

原始 pipeline 入口：`src/edit.py`（`--lifestyle` 启用云模型路径）。  
批量云推理：`src/batch_cloud_edit.py`、`run_cloud_23_male_full.sh`。  
一键可视化 + quick 推理：`run_cloud_pipeline.sh`。

---

## 8. 配置与运行

### 配置文件

`config/lifestyle_factors.yaml`：定义 6 种生活方式的论域、文献、RR、prompt 关键词及全局 meta 参数。

### 常用命令

```bash
# 仅生成 figures/cloud 下图表
bash run_cloud_pipeline.sh viz-only

# quick：4 生活方式 × 1 云滴
bash run_cloud_pipeline.sh quick

# full：4 生活方式 × 2 云滴
bash run_cloud_pipeline.sh full
```

### 运行时可调参数

| 方式 | 说明 |
|------|------|
| 修改 YAML 中 `cmin`/`cmax` | 改变 Ex、En，间接改变全部映射 |
| 修改 `meta.he_k` | 改变 He |
| `--droplet_index` | 选择云滴分支（0=偏保守，1=偏激进） |
| `--seed` | 控制云滴采样随机性 |
| `--lifestyle` | 选择生活方式键名 |
| `--cloud_config` | 指定备用 YAML 路径 |

---

## 9. 代码文件索引

| 路径 | 职责 |
|------|------|
| `config/lifestyle_factors.yaml` | 生活方式与文献配置 |
| `src/cloud/cloud_model.py` | 标准云参数、隶属度、正向云发生器 |
| `src/cloud/lifestyle.py` | 云 → SAR 映射、prompt 生成、manifest |
| `src/edit.py` | 单张推理入口（`--lifestyle`） |
| `src/batch_cloud_edit.py` | 单进程批量推理 |
| `src/flux/modules/layers.py` | SAR 注入（消费 edit_weight 等） |
| `scripts/visualize_cloud.py` | 七张云模型专题图 |
| `run_cloud_pipeline.sh` | 可视化 + quick/full 推理 |

---

## 10. 相关目录结构

```
agingmultiverse/
├── config/lifestyle_factors.yaml
├── docs/
│   ├── cloud_model_overview.md          # 本文档
│   └── cloud_model_design_rationale.md  # 设计思路文档
├── figures/cloud/
│   ├── 01_cloud_droplets_scatter.png
│   ├── 02_membership_curves.png
│   ├── 03_param_mapping.png
│   ├── 04_rr_vs_ex_derivation.png
│   ├── 05_aging_tree.png
│   ├── 06_joint_cloud_2d_lifestyles.png
│   └── 07_joint_cloud_comparison.png
└── output/cloud/
    ├── manifest.json
    ├── baseline_healthy_d0_age60.jpg
    ├── smoking_heavy_d0_age60.jpg
    ├── sun_exposure_d0_age60.jpg
    └── smoking_sun_combined_d0_age60.jpg
```
