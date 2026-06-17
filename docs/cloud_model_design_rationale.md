# 云模型驱动老化 Multiverse — 设计思路文档

本文档说明：**为什么**在 Aging Multiverse 中引入正态云模型、**如何**想到用 Ex/En/He 映射到扩散编辑参数、以及**怎样**在代码中一步步落地。  
面向需要理解设计动机、扩展参数或撰写论文方法部分的读者。

---

## 1. 问题从哪来

### 1.1 原始 Aging Multiverse 的能力边界

原始系统（见 README 与 `src/edit.py`）已经实现了一套 **training-free** 的老化编辑：

1. 用 FLUX 对源图做 inversion，缓存 attention 中的 K/V 特征；
2. 在去噪阶段，将预计算的 **aging direction**（`direction/` 目录下的 `.pth`）注入 attention；
3. 注入强度主要由**年龄差**决定：`edit_weight ≈ (target_age − input_age) / (age_high − age_low)`。

这套机制回答的问题是：**「从 A 岁变成 B 岁」**。  
但论文与项目 teaser 的核心叙事是：**老化是一棵树，不是一条线**——吸烟、日晒、运动等生活方式会把你带到不同的「60 岁」。

原始代码里缺少的是一层**显式、可解释、可采样**的「生活方式 → 控制量」中间表示。

### 1.2 需要同时满足的三个约束

在设计扩展时，有三个约束必须同时成立：

| 约束 | 说明 |
|------|------|
| **可解释** | 每个分支能对应文献或医学概念，而非黑箱调参 |
| **可计算** | 输出必须是扩散模型能消费的连续标量/向量（edit_weight 等） |
| **可分支** | 同一概念下允许多个略有差异的样本，支撑 Multiverse |

单纯加大 `edit_weight` 或改 prompt 可以满足第 2 点，但无法系统满足第 1、3 点。  
这是引入云模型的直接动机。

---

## 2. 为什么选云模型，而不是别的方法

### 2.1 候选方案对比

| 方案 | 优点 | 为何不采用 |
|------|------|------------|
| 直接手工调 3 个 SAR 参数 | 实现简单 | 无法对应文献，难以复现，分支无结构 |
| 用 RR 线性缩放 edit_weight | 有文献依据 | 只有一维强度，没有「概念模糊度」 |
| 训练 lifestyle 条件 LoRA | 效果可能更好 | 违背 training-free 原则，数据需求大 |
| 贝叶斯网络 / 因果图 | 表达力强 | 与扩散推理链路距离远，工程重 |
| **正态云模型** | 三参数有明确语义；自带采样器；文献成熟 | 需设计映射到 SAR 的规则 |

### 2.2 云模型的独特契合点

李德毅**正态云模型**用三个数字描述一个模糊概念：

- **Ex（期望）**：概念落在哪里；
- **En（熵）**：概念有多模糊；
- **He（超熵）**：对「模糊程度」本身有多不确定。

这与老化 Multiverse 的需求高度同构：

- 「重度吸烟导致更严重的面部老化」→ Ex 应该更大；
- 「吸烟有害，但个体差异大」→ En、He 应该更大；
- 「同一个人也可能有多种老化轨迹」→ 正向云发生器天然产出**云滴**集合。

云模型因此不是装饰，而是**连接医学概念与生成模型旋钮的桥梁**。

---

## 3. 从文献到论域：第一步设计

### 3.1 定义统一论域

在 `config/lifestyle_factors.yaml` 中，将所有生活方式映射到同一论域：

```
面部老化加速指数 ∈ [0, 100]
```

0 表示接近健康老化，100 表示极端加速老化。  
这使得不同因素（吸烟、日晒、运动）可以在**同一坐标系**上比较——这是画 `01_cloud_droplets_scatter.png` 和 `04_rr_vs_ex_derivation.png` 的前提。

### 3.2 用文献 RR/OR 锚定 cmin、cmax

每种生活方式不直接拍脑袋设 Ex，而是设**区间** `[cmin, cmax]`：

| 生活方式 | RR/OR（文献） | 论域设计直觉 |
|----------|---------------|--------------|
| 健康对照 | ~1.0 | 低区间 [0, 15] |
| 规律运动 | ~0.85 | 更低 [0, 10] |
| 重度吸烟 | 3.21 | 中高 [45, 70] |
| 长期日晒 | 2.65 | 中 [35, 55] |
| 吸烟+日晒 | 11.4 | 极高 [75, 95] |

设计原则：
- RR 越高，区间整体越靠右；
- Combo 因素取**更高**区间，而非简单相加，体现协同加速；
- 每个条目保留 `literature` 字段，保证可追溯。

### 3.3 标准云公式自动算 Ex、En、He

见 `src/cloud/cloud_model.py`：

```
Ex = (cmax + cmin) / 2
En = (cmax - cmin) / 6      # 3σ 原则覆盖论域
He = he_k × En              # 默认 he_k = 0.1
```

采用标准云而非手动设 Ex/En，是为了：
- 与云模型文献（PMC6170556 等）一致；
- 让 **cmin/cmax 成为唯一需要人工锚定的量**，降低调参维度；
- En 随区间宽度自动变大——区间宽的概念天然更「模糊」。

---

## 4. 从云参数到 SAR 旋钮：核心映射设计

扩散模型侧已有三个「旋钮」（见 `layers.py` 中 `_sar_params` 与注入逻辑）：

1. `edit_weight` — 老化方向加多少；
2. `guidance_strength` — inversion 特征引导多强；
3. `inject_step` — 多少步做注入。

设计问题是：**Ex、En、He 分别该管哪个旋钮？**

### 4.1 Ex / 云滴 x → edit_weight（「老多少」）

```python
edit_weight = age_base × (droplet_x / ref_Ex)
```

思路：
- 原始系统只有 `age_base`（年龄因素）；
- 云模型的 Ex（或采样云滴 x）提供**生活方式强度倍率**；
- 用 `ref_Ex = 57.5`（重度吸烟 Ex）归一化，使健康对照接近下限 0.15，吸烟接近 0.7–1.2；
- **年龄与生活方式是乘法关系**，符合「同样活到 60 岁，吸烟者看起来比健康者更老」的直觉。

为何用云滴 x 而非固定 Ex？  
→ 支撑 Multiverse：`droplet_index` 取排序后不同分位，同一「吸烟」概念也有强弱分支。

### 4.2 En → inject_step（「注入多久」）

```python
inject_step = 2 + En / ref_En × 6    # clip 到 [2, 12]
```

思路：
- En 大 → 概念边界宽 → 老化表现空间更大 → 需要**更多去噪步**逐步注入；
- En 小（健康对照 En=2.5）→ inject=6；
- En 大（吸烟 En=4.17）→ inject=8。

物理类比：模糊概念需要更长的「软着陆」过程，而不是一步硬拽。

### 4.3 He → guidance_strength（「注入多硬」）

```python
guidance_strength = 0.3 + 0.4 × (1 - He / ref_He)    # clip 到 [0.25, 0.75]
```

思路：
- He 大 → 对 En 本身也不确定 → 概念更「飘」→ 应**减弱**硬引导，避免过拟合到单一老化轨迹；
- He 小（健康 He=0.25）→ gs≈0.46，引导相对强；
- He 大（吸烟 He=0.42）→ gs≈0.30，引导更柔和。

这与 `layers.py` 中 `k = k + guidance_strength * cross_attn(...)` 的作用一致：gs 越小，inversion 特征对当前步的拉动越弱。

### 4.4 映射设计小结

| 云参数 | 语义 | SAR 旋钮 | 设计隐喻 |
|--------|------|----------|----------|
| Ex / x | 概念中心 / 实例强度 | edit_weight | 老化幅度 |
| En | 概念模糊度 | inject_step | 注入时间跨度 |
| He | 元不确定性 | guidance_strength | 注入刚性 |

三张图 `03_param_mapping.png` 即此设计的可视化验证。

---

## 5. 双通道控制：为何还要 prompt

仅调 SAR 参数，模型知道「老多少」，但不一定知道「老成什么样」——是皱纹、色斑还是松弛？

因此在 `lifestyle.py` 中增加 `build_target_prompt`：

```yaml
prompt_template: >-
  A photo of person at {age} years old with {prompt_keywords}, ...
```

每种生活方式有独立 `prompt_keywords`：
- 吸烟：`deep wrinkles, dull grayish skin, visible lip lines`
- 日晒：`sun spots, uneven pigmentation, leathery texture`

**设计决策**：
- 云参数 → 控制**几何/注意力**层面的老化幅度（SAR）；
- 文献关键词 → 控制**语义/外观**层面的老化类型（prompt）；
- 两者解耦，便于单独做消融（只改 prompt / 只改云映射）。

---

## 6. Multiverse 分支：正向云发生器的角色

### 6.1 为何需要云滴采样

若每次都用 Ex 作为强度，同一 `lifestyle_key` 永远生成相同参数，**Multiverse 退化为单宇宙**。

`forward_cloud_drops`（李德毅正向云算法）的做法：

```
En′ ~ N(En, He)
x   ~ N(Ex, En′)
μ   = exp(−(x−Ex)² / 2En′²)
```

每次采样 200 个云滴，取 `sort(x)[droplet_index]` 作为 `droplet_x`。  
`droplet_index=0` 偏保守，`=1` 偏激进——**同一概念、不同个体轨迹**。

### 6.2 与 seed 的关系

`resolve_lifestyle_run(..., seed=42+d)` 保证：
- 可复现（固定 seed 重现同一云滴）；
- 不同 droplet 用不同 seed 偏移，分支间有差异。

---

## 7. 可视化设计：七张图各自的论证角色

`scripts/visualize_cloud.py` 的图不是副产品，而是设计论证链的可视化：

| 图 | 论证什么 |
|----|----------|
| 01 云滴散点 | 概念在论域上可分离 |
| 02 隶属度曲线 | En 差异导致边界形状不同 |
| 03 参数映射 | 云→SAR 映射合理、单调 |
| 04 RR→Ex | 文献风险与云期望一致 |
| 05 老化树 | 映射最终产生可辨别的视觉分支 |
| 06 二维联合云 | 多因素可在统一不确定性空间表达 |
| 07 三对比 | 叠加因素云簇迁移符合直觉 |

二维联合云（06、07）中，第二维「个体变异指数」取 En 的衍生量，联合确定度用几何平均 μ_joint = √(μ_x·μ_y)，用于论文级「Multiverse 不确定性几何」展示，尚未直接进入推理映射（属于**展示层扩展**）。

---

## 8. 工程落地路径

设计并非一次到位，而是按依赖顺序分层实现：

```
Layer 1  cloud_model.py      纯数学：标准云 + 正向发生器
Layer 2  lifestyle_factors.yaml   领域知识：文献 → 论域
Layer 3  lifestyle.py        映射 + prompt + manifest
Layer 4  edit.py             接入已有 SAR 推理（--lifestyle）
Layer 5  layers.py           消费 edit_weight / guidance_strength
Layer 6  visualize_cloud.py  论证可视化
Layer 7  batch_cloud_edit.py 批量推理优化
```

### 8.1 为何接入 `edit.py` 而非重写

原始 `edit.py` 已有完整的 inversion → denoise → decode 流程。  
云模型扩展采用**最小侵入**：

```python
if args.lifestyle:
    cloud_run = resolve_lifestyle_run(...)
    args.inject = cloud_run["inject_step"]
    info["edit_weight"] = cloud_run["edit_weight"]
    info["guidance_strength"] = cloud_run["guidance_strength"]
```

不修改扩散核心，只在 `info` 字典中**覆盖** SAR 参数。  
`_sar_params()` 在 `layers.py` 中优先读 `info` 里的云映射值，否则回退到年龄公式——保证向后兼容。

### 8.2 manifest 的必要性

Multiverse 会产生多分支、多参数组合。`manifest.json` 记录每次运行的完整上下文，解决：
- 论文附图需要标注 Ex、ew；
- 老化树自动排版；
- 日后复现不需翻日志。

---

## 9. 设计中的已知简化与可扩展方向

### 9.1 当前简化

| 简化 | 说明 |
|------|------|
| 二维联合云未进推理 | 06/07 图仅用于展示，第二维未映射到参数 |
| RR 不直接进入公式 | RR 用于锚定 cmin/cmax 与作图，推理读的是 Ex/En/He |
| 运动（exercise）未进 quick 推理 | 在 YAML 中已定义，quick 脚本未选用 |
| 云滴选取用 sort 分位 | 简单稳健，未用 μ 加权采样 |

### 9.2 可扩展方向

1. **CLI 暴露 `--Ex/--En/--He`**：绕过 YAML 做消融；
2. **μ 加权云滴采样**：高确定度云滴优先；
3. **二维联合云进推理**：如用 y 维控制「纹理 vs 结构」老化；
4. **En 同时影响 edit_weight 幅度**：目前 En 只影响 inject_step；
5. **与 direction 目录联动**：不同生活方式使用不同预计算 direction 子集。

---

## 10. 设计决策一句话总结

> 流行病学给出**离散的、有文献的**生活方式风险；  
> 正态云模型给出**连续的、可采样的**概念表示；  
> Ex/En/He 到 SAR 参数的映射给出**可执行的**扩散控制；  
> 正向云发生器给出**Multiverse 分支**；  
> prompt 关键词给出**语义可辨**的老化外观；  
> manifest 与七张图给出**可解释、可复现**的完整证据链。

这套设计使 Aging Multiverse 从「按年龄编辑」升级为「按生活方式风险概念编辑」，且全程保持 training-free，与原始论文技术路线一致。

---

## 11. 参考代码入口（实现对照）

| 设计环节 | 代码位置 |
|----------|----------|
| 标准云公式 | `src/cloud/cloud_model.py::standard_cloud_params` |
| 正向云发生器 | `src/cloud/cloud_model.py::forward_cloud_drops` |
| 云→SAR 映射 | `src/cloud/lifestyle.py::map_cloud_to_edit_params` |
| 运行解析 | `src/cloud/lifestyle.py::resolve_lifestyle_run` |
| SAR 消费 | `src/flux/modules/layers.py::_sar_params` |
| 注入步控制 | `src/flux/sampling.py::denoise` |
| 推理入口 | `src/edit.py`（`--lifestyle`） |
| 领域配置 | `config/lifestyle_factors.yaml` |
| 可视化论证 | `scripts/visualize_cloud.py` |

更完整的产出物说明见同目录 **[cloud_model_overview.md](./cloud_model_overview.md)**。
