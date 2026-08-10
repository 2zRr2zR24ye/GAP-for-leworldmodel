# GAP — Goal-Attention Predictor

**GAP（Goal-Attention Predictor）**：一个面向目标引导的机器人操控任务的**目标注意力动作预测器**。

在基于 JEPA 的世界模型（LeWM）中，规划任务通常由 **CEM**（Cross-Entropy Method）完成——每次重规划都要对数千条候选动作序列各做一次多步世界模型 rollout（一个动作块就要上万次前向推理），开销极大。GAP 把这一过程**压缩成一次前向推理**：

```
GAP:  f(z_t, z_goal, h)  →  一段完整的动作块序列
```

它直接学习"当前状态 + 目标状态 + 剩余步数 → 动作"，规划耗时降低约 **两个数量级**，成功率同时保持甚至超过 CEM 基线。本仓库基于 [LeWorldModel](https://github.com/leggedrobotics/le_world_model) 构建。

---

## 结果概览

### 成功率（% ，mean ± std over seeds）

| 环境 | CEM  | GAP |
|------|:---:|:---:|
| **TwoRoom** | 84.40 ± 2.33 | **100.00 ± 0.00** |
| **Cube**    | 62.80 ± 5.74 | **99.20 ± 0.98** |
| **Reacher** | 85.20 ± 2.71 | **96.40 ± 2.15** |
| **PushT**   | 89.20 ± 3.49 | 88.80 ± 2.60 |

### 规划耗时（公平口径：CEM `batch_size=50`、GAP 每次重算 goal 嵌入）

| 环境 | CEM 每次规划 | GAP 每次规划 | 每帧规划（CEM → GAP） | 加速比 |
|------|:---:|:---:|:---:|:---:|
| TwoRoom | 6133 ms | 17.8 ms | 245 → 3.6 ms | **≈ 69×** |
| Cube    | 6335 ms | 18.1 ms | 253 → 3.6 ms | **≈ 70×** |
| Reacher | 7552 ms | 17.3 ms | 302 → 3.5 ms | **≈ 87×** |
| PushT   | 6081 ms | 17.8 ms | 243 → 3.6 ms | **≈ 68×** |

> CEM 单次规划覆盖 25 帧（重规划间隔），GAP 单次规划覆盖 5 帧；上表按"每帧耗时"归一化对比。
> 注：CEM 在每环境上跑 5 个种子，GAP 跑 10 个种子，种子一一对应（前 5 个一致）。

### 成功演示（GAP 单次前向规划，三栏 = Ours | CEM | 目标）

<p align="center">
  <img src="assets/videos/tworoom1.gif" width="30%">
  <img src="assets/videos/tworoom2.gif" width="30%">
</p>
<p align="center"><b>TwoRoom</b></p>

<p align="center">
  <img src="assets/videos/cube1.gif" width="30%">
  <img src="assets/videos/cube2.gif" width="30%">
</p>
<p align="center"><b>Cube</b></p>

<p align="center">
  <img src="assets/videos/reacher1.gif" width="30%">
  <img src="assets/videos/reacher2.gif" width="30%">
</p>
<p align="center"><b>Reacher</b></p>

<p align="center">
  <img src="assets/videos/pusht1.gif" width="30%">
  <img src="assets/videos/pusht2.gif" width="30%">
</p>
<p align="center"><b>PushT</b></p>

---

## 方法

### GapActor：目标注意力动作预测器

<p align="center">
  <img src="assets/GAP.png" alt="GapActor 架构图" width="48%">
</p>

设计要点：

1. **不直接拼接 `z_t` 与 `z_goal`**——一层交叉注意力让模型自己学"当前状态的哪些子空间、和目标的哪些子空间相关"（Q = 当前状态分组，K/V = 目标状态分组）。
2. **位移残差 `z_goal - z_t`** 作为强先验（方向和剩余距离），叠加到注意力输出上。
3. **当前状态直连**（再 concat `z_t`），送入 3 层 MLP；每层用 **FiLM(h)** 调制，其中 `h`（剩余动作块数）经正弦位置编码映射成条件向量——同一个网络因此能对"距离目标还有多远"做出自适应决策。

### 两阶段训练

| 阶段 | 内容 |
|------|------|
| **Stage 1：离线编码** | 把**训练集**所有 episode 用冻结的 LeWM encoder 编码成 latent memmap 缓存（episode 级划分，默认留出 10% 作 holdout test，防泄漏） |
| **Stage 2：多步模仿** | 从缓存里随机采样 `(z_t, z_goal, a_t, a_{t+1}, a_{t+2}, h)`，用多步模仿损失训练 GapActor（3 个动作块加权 MSE，权重 1.0 / 0.2 / 0.1，越靠前的块越重要） |

### 推理：滚动时域控制

评估时 GAP 扮演 `BasePolicy`（与 CEM 完全相同的接口）：

1. 编码当前帧与目标帧 → `z_t, z_goal`；
2. 调用一次 `actor(z_t, z_goal, h)` 得到 3 个动作块；
3. 逐帧执行**第一个**动作块（连续 5 帧），步进 5 帧后再重规划；
4. `h = ceil((预算 − 已走步数) / 5)`，夹在 `[1, 50]`（训练分布内）。

多预测的 2 个动作块只作为额外监督信号，不参与执行。

---

## 项目结构

```
GAP/
├── README.md                  # 本文档
├── LICENSE
├── assets/
│   ├── GAP.png                # GapActor 架构图
│   ├── videos/                # 成功演示 GIF（4 个环境各 2 段，Ours | CEM | 目标）
│   └── lewm.gif
├── config/
│   ├── eval/                  # 评估配置：cube / pusht / reacher / tworoom + solver
│   └── train/                 # 世界模型训练配置：lewm + model + data
│
├── gap.py                     # ★ GapActor 模型 + 两阶段训练（命令行入口）
├── eval_gap.py                # ★ 唯一评估脚本（method=gap | cem 两用）
│
├── jepa.py                    # LeWM：JEPA 封装（编码 / 预测 / rollout / 代价）
├── module.py                  # LeWM：Transformer 等基础模块
├── train.py                   # 世界模型训练（Hydra + Lightning）
└── utils.py                   # 训练工具（归一化、checkpoint）
```

---

## 环境

核心依赖（其余为可移植的纯 PyTorch 代码）：

```
torch, torchvision
numpy, scikit-learn, einops, tqdm
hydra-core, omegaconf
lightning, wandb
stable_pretraining, stable_worldmodel   # LeWM 上游包
hdf5plugin                              # 读取 .h5 数据（PushT/Cube）
```

读取 HDF5 数据前需设置插件路径（`eval_gap.py` 内部已处理，手动跑 h5 工具时加上）：

```bash
export HDF5_PLUGIN_PATH=$(python -c "import hdf5plugin; print(hdf5plugin.PLUGIN_PATH)")
```

---

## 数据准备

数据集为 `.h5` 格式，包含 `pixels`、`action`、`step_idx` 与 episode 索引列（PushT 用 `episode_idx`，Cube 用 `ep_idx`）。推子任务官方数据为 `pusht_expert_train.h5.zst`，解压：

```bash
# zstd 压缩格式，用 zstd 解压（不要用 gzip）
zstd -d pusht_expert_train.h5.zst
```

---

## 训练

### 1. （可选）训练 LeWM 世界模型

```bash
python train.py --config-name=lewm data/dataset.pusht.yaml
```

> 本项目评估用的是预训练 + 转换后的 `*_object.ckpt`；世界模型是冻结的，不需要重训。

### 2. 训练 GapActor

```bash
python gap.py \
    --ckpt /root/autodl-tmp/pusht_lewm_object.ckpt \
    --data /root/autodl-tmp/pusht_expert_train.h5 \
    --cache-dir gap_cache_pusht \
    --epochs 30 \
    --output gap_pusht.pt
```

第一次运行会先做 **Stage 1**：把训练集全部编码成 latent 缓存（会生成 `gap_cache_*/{latents,actions}.dat` 与 `index.npy`），随后进入 **Stage 2** 多步模仿训练。结束后保存 `gap_pusht.pt`（含模型 config + 权重），供评估直接加载。

---

## 评估

评估脚本只有 **`eval_gap.py`** 一个，用 `method` 开关选择 GAP 还是 CEM 基线：

```bash
# GAP 方法
python eval_gap.py --config-name=pusht \
    +lewm_ckpt=/root/autodl-tmp/pusht_lewm_object.ckpt \
    +gap_ckpt=/root/autodl-tmp/le-wm-main/gap_pusht.pt \
    +test_ids=/root/autodl-tmp/le-wm-main/gap_cache_pusht/test_ep_ids.npy \
    eval.dataset_name=/root/autodl-tmp/pusht_expert_train.h5 \
    +method=gap

# CEM 基线（同一批 holdout test episode，种子一致，可公平对比）
python eval_gap.py --config-name=pusht \
    +lewm_ckpt=/root/autodl-tmp/pusht_lewm_object.ckpt \
    +test_ids=/root/autodl-tmp/le-wm-main/gap_cache_pusht/test_ep_ids.npy \
    eval.dataset_name=/root/autodl-tmp/pusht_expert_train.h5 \
    +method=cem
```

---

## License

见 [LICENSE](LICENSE)。代码基于 [LeWorldModel](https://github.com/leggedrobotics/le_world_model)（MIT）二次开发。
