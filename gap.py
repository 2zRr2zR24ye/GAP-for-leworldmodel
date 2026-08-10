"""
GapActor — GAP (Goal-Attention Predictor) 目标引导的动作预测器。

模型:  f(z_t, z_goal, h)  ->  [a_t, a_{t+1}, a_{t+2}]    三个动作块

  z_t 与 z_goal          一层交叉注意力（Q = z_t 分组, K/V = z_goal 分组）
  + (z_goal - z_t)       位移残差（方向 + 剩余距离）
  + concat(z_t)          当前状态直连
  -> 3 层 MLP，每层 FiLM(h) 调制
  -> 3 个动作块，MSE 权重 1.0 / 0.2 / 0.1

流程:
  Stage 1: 把所有训练 episode 编码成 latent 存盘（test episode 留出，防泄漏）
  Stage 2: 从缓存 latent 训练 actor（多步模仿）

用法:
  python gap.py --ckpt <lewm_object.ckpt> --data <data.h5> --cache-dir gap_cache ...
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


# ═══════════════════════════════════════════════════════════
# GapActor
# ═══════════════════════════════════════════════════════════

class GapActor(nn.Module):
    """
    输入 (z_t, z_goal, h) -> 输出 num_blocks 个动作块。

    设计要点:
      1. 不直接拼接 z_t, z_goal —— 让一层交叉注意力自己学"当前状态哪些
         子空间、和目标的哪些子空间相关"。
      2. 交叉注意力输出与位移 (z_goal - z_t) 相加，位移是强先验（方向+距离）。
      3. 再 concat 当前 z_t（当前状态直连），过 3 层 FiLM(h) 调制的 MLP。
    """

    def __init__(self, latent_dim=192, action_dim=10, num_blocks=3,
                 num_groups=6, hidden_dim=256, num_heads=4, num_layers=3,
                 time_dim=64, max_horizon=50, dropout=0.1):
        super().__init__()
        assert latent_dim % num_groups == 0
        self.latent_dim = latent_dim
        self.action_dim = action_dim          # 单个动作块维度 = raw_dim * frameskip
        self.num_blocks = num_blocks
        self.num_groups = num_groups
        self.group_dim = latent_dim // num_groups
        self.hidden_dim = hidden_dim
        self.max_horizon = max_horizon

        # ── horizon 正弦位置表 -> 条件向量 c ──
        pe = torch.zeros(max_horizon + 1, time_dim)
        pos = torch.arange(max_horizon + 1).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, time_dim, 2).float() * (-np.log(10000.0) / time_dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, 128), nn.GELU(), nn.Linear(128, hidden_dim))

        # ── 一层交叉注意力：Q = z_t 分组, K/V = z_goal 分组 ──
        self.q_proj = nn.Linear(self.group_dim, hidden_dim)
        self.k_proj = nn.Linear(self.group_dim, hidden_dim)
        self.v_proj = nn.Linear(self.group_dim, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True, dropout=dropout)
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(num_groups * hidden_dim, latent_dim)   # 回到 latent 空间

        # ── 3 层 MLP，每层 FiLM h 调制 ──
        self.mlp_in = nn.Linear(2 * latent_dim, hidden_dim)              # [差异, z_t]
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            for _ in range(num_layers)
        ])
        self.film_gamma = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.film_beta = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        for g, b in zip(self.film_gamma, self.film_beta):
            nn.init.zeros_(g.weight)
            nn.init.zeros_(g.bias)
            nn.init.zeros_(b.weight)
            nn.init.zeros_(b.bias)
        self.action_head = nn.Linear(hidden_dim, action_dim * num_blocks)

    def forward(self, z_t, z_goal, h):
        B = z_t.size(0)
        m = z_goal - z_t                                        # 位移残差

        # 交叉注意力：当前状态(组) 关注 目标(组)
        q = self.q_proj(z_t.reshape(B, self.num_groups, self.group_dim))
        k = self.k_proj(z_goal.reshape(B, self.num_groups, self.group_dim))
        v = self.v_proj(z_goal.reshape(B, self.num_groups, self.group_dim))
        x, _ = self.cross_attn(q, k, v)                         # (B, G, hidden)
        x = self.attn_norm(x)
        x = self.out_proj(x.reshape(B, -1))                     # (B, latent_dim)
        x = x + m                                               # + 位移

        # 当前状态直连 + h 调制 MLP
        x = self.mlp_in(torch.cat([x, z_t], dim=-1))            # (B, hidden)
        h_norm = (h.float().clamp(0, self.max_horizon) / self.max_horizon).clamp(0, 1)
        h_idx = (h_norm * self.max_horizon).long()
        c = self.time_mlp(self.pe[h_idx])                       # (B, hidden)
        for layer, g, b in zip(self.layers, self.film_gamma, self.film_beta):
            x = layer(x)
            x = x * (1 + g(c)) + b(c)                           # FiLM 调制
        return self.action_head(x)                              # (B, num_blocks * action_dim)


# ═══════════════════════════════════════════════════════════
# Stage 1: 编码所有训练 episode 到磁盘（test episode 留出）
# ═══════════════════════════════════════════════════════════

@torch.no_grad()
def build_latent_cache(encoder, h5_path, device, a_dim, cache_dir,
                       test_ratio=0.1, test_seed=0):
    """把训练 episode 编码成 latent 存盘；test episode 不编码，防止泄漏。"""
    os.makedirs(cache_dir, exist_ok=True)
    lat_path = os.path.join(cache_dir, "latents.dat")
    act_path = os.path.join(cache_dir, "actions.dat")
    idx_path = os.path.join(cache_dir, "index.npy")

    if os.path.exists(idx_path):
        print(f"  Cache exists: {cache_dir}")
        return load_index(cache_dir)

    encoder.eval().to(device)

    import h5py
    h5f = h5py.File(h5_path, "r")
    if "episode_idx" in h5f:
        ep_col = "episode_idx"          # Push-T
    elif "ep_idx" in h5f:
        ep_col = "ep_idx"               # Cube
    else:
        raise KeyError(f"No episode index column in {h5_path}: {list(h5f.keys())}")
    all_ep_idx = h5f[ep_col][:]

    # Pass 1: 找 episode 边界（数据按 episode 连续存放）
    print("Pass 1: finding episode boundaries ...")
    diffs = np.diff(all_ep_idx)
    boundaries = np.where(diffs != 0)[0] + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(all_ep_idx)]])

    total_frames = 0
    ep_list = []        # (ep_id, start_offset, length, row_lo, row_hi)
    for lo, hi in tqdm(zip(starts, ends), desc="Count"):
        T = hi - lo
        if T < 10:
            continue
        ep_list.append((int(all_ep_idx[lo]), total_frames, T, lo, hi))
        total_frames += T

    # ── episode 级 train/test 划分（holdout）──
    rng = np.random.default_rng(test_seed)
    n_test = max(1, int(round(len(ep_list) * test_ratio)))
    test_pos = set(rng.choice(len(ep_list), n_test, replace=False).tolist())
    test_ep_ids = [ep_list[i][0] for i in sorted(test_pos)]
    np.save(os.path.join(cache_dir, "test_ep_ids.npy"), np.array(test_ep_ids))
    print(f"  Holdout: {len(test_ep_ids)}/{len(ep_list)} test episodes "
          f"(saved -> {os.path.join(cache_dir, 'test_ep_ids.npy')})")

    # 只保留训练 episode，重算起始偏移
    new_ep_list = []
    offset = 0
    for i, ep in enumerate(ep_list):
        if i in test_pos:
            continue
        new_ep_list.append((ep[0], offset, ep[2], ep[3], ep[4]))
        offset += ep[2]
    ep_list = new_ep_list
    total_frames = offset

    # 预分配 memmap
    lat_fp = np.memmap(lat_path, dtype="float32", mode="w+", shape=(total_frames, 192))
    act_fp = np.memmap(act_path, dtype="float32", mode="w+", shape=(total_frames, a_dim))
    ep_index = np.zeros((len(ep_list), 2), dtype=np.int32)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 1, 3)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 1, 3)

    # Pass 2: 逐 episode 编码 + 写盘
    print(f"Pass 2: encoding {len(ep_list)} train episodes -> {cache_dir} ...")
    for i, (ep_id, start, length, lo, hi) in enumerate(tqdm(ep_list, desc="Encode")):
        pixels = h5f["pixels"][lo:hi]          # (T, H, W, C) uint8
        raw_act = h5f["action"][lo:hi]         # (T, raw_dim)
        T = hi - lo

        pix = (torch.from_numpy(pixels).float().to(device) / 255.0 - mean) / std
        pix = F.interpolate(pix.permute(0, 3, 1, 2), size=(224, 224),
                            mode="bilinear", align_corners=False)
        z = encoder(pix, interpolate_pos_encoding=True).last_hidden_state[:, 0].cpu().numpy()

        lat_fp[start:start + T] = z
        act_fp[start:start + T] = raw_act.astype(np.float32)
        ep_index[i] = (start, T)
        del pix, z

    lat_fp.flush()
    act_fp.flush()
    h5f.close()
    np.save(idx_path, ep_index)

    print(f"  {len(ep_list)} episodes, {int(ep_index[:, 1].sum())} frames written")
    return ep_index, lat_path, act_path


def load_index(cache_dir):
    return (np.load(os.path.join(cache_dir, "index.npy")),
            os.path.join(cache_dir, "latents.dat"),
            os.path.join(cache_dir, "actions.dat"))


# ═══════════════════════════════════════════════════════════
# Stage 2: 多步模仿数据集（从缓存 latent）
# ═══════════════════════════════════════════════════════════

class LatentDataset(torch.utils.data.Dataset):
    """
    采样 (z_t, z_goal, a_t, a_{t+1}, a_{t+2}, h)。

    z_goal = z_{t + h*frameskip}（未来 h 个动作块处的 latent）
    a_{t+k} = 第 k 个动作块（连续 frameskip 个原始动作拼接而成）
    """

    def __init__(self, ep_index, lat_path, act_path, latent_dim=192,
                 action_dim=10, frameskip=5, num_blocks=3, max_horizon=50):
        self.ep_index = ep_index
        n_total = ep_index[-1, 0] + ep_index[-1, 1]
        self.lat = np.memmap(lat_path, dtype="float32", mode="r", shape=(n_total, latent_dim))
        self.act = np.memmap(act_path, dtype="float32", mode="r", shape=(n_total, action_dim))
        self.frameskip = frameskip
        self.block_dim = action_dim * frameskip
        self.num_blocks = num_blocks
        self.max_horizon = max_horizon
        self.n_ep = len(ep_index)

    def __len__(self):
        return min(self.n_ep * 200, 768_000)

    def __getitem__(self, _):
        ep = np.random.randint(0, self.n_ep)
        start, T = self.ep_index[ep]

        # 需要 num_blocks 个完整动作块 + frameskip 帧余量
        span = self.num_blocks * self.frameskip
        if T <= span + self.frameskip:
            return self.__getitem__(np.random.randint(0, self.n_ep))
        t = np.random.randint(0, T - span - self.frameskip)

        # h：剩余动作块数，保证 z_goal 存在且不越界
        max_h = min(self.max_horizon, (T - t) // self.frameskip - self.num_blocks)
        h = np.random.randint(1, max_h + 1) if max_h >= 1 else 1

        z_t = torch.from_numpy(self.lat[start + t].copy()).float()
        z_goal = torch.from_numpy(self.lat[start + t + h * self.frameskip].copy()).float()

        # 第 k 个动作块 = frameskip 个连续原始动作拼接
        a_blocks = []
        for k in range(self.num_blocks):
            block = np.concatenate(
                [self.act[start + t + k * self.frameskip + j] for j in range(self.frameskip)],
                axis=-1)
            a_blocks.append(torch.from_numpy(block).float())

        return (z_t, z_goal, *a_blocks, h)


def collate(batch):
    z_t = torch.stack([b[0] for b in batch])
    z_g = torch.stack([b[1] for b in batch])
    a_blocks = [torch.stack([b[2 + k] for b in batch]) for k in range(len(batch[0]) - 3)]
    h = torch.tensor([b[-1] for b in batch])
    return z_t, z_g, *a_blocks, h


# ═══════════════════════════════════════════════════════════
# Loss: 多步模仿，MSE 权重 1.0 / 0.2 / 0.1
# ═══════════════════════════════════════════════════════════

def multi_step_loss(model, z_t, z_goal, h, a_blocks, weights=(1.0, 0.2, 0.1)):
    """逐动作块加权 MSE；越靠前的块权重越高（近期动作为准）。"""
    pred = model(z_t, z_goal, h)                        # (B, num_blocks * action_dim)
    preds = pred.split(model.action_dim, dim=-1)
    total = 0.0
    for w, p, t in zip(weights, preds, a_blocks):
        total = total + w * F.mse_loss(p, t)
    return {"loss": total}


# ═══════════════════════════════════════════════════════════
# 训练
# ═══════════════════════════════════════════════════════════

def train(model, dataloader, num_epochs=30, lr=1e-4, weights=(1.0, 0.2, 0.1),
          device=torch.device("cuda")):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs)

    for epoch in range(num_epochs):
        el = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}", ncols=120)
        for batch in pbar:
            z_t, z_goal, *a_blocks, h = (x.to(device) for x in batch)
            losses = multi_step_loss(model, z_t, z_goal, h, a_blocks, weights)
            opt.zero_grad()
            losses["loss"].backward()
            opt.step()
            el += losses["loss"].item()
            pbar.set_postfix(loss=f"{losses['loss'].item():.4f}")

        sched.step()
        print(f"  avg  loss={el/len(dataloader):.6f}  lr={sched.get_last_lr()[0]:.2e}")

    return model


# ═══════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="GapActor trainer (multi-step imitation)")
    p.add_argument("--ckpt", required=True, help="LeWM _object.ckpt path")
    p.add_argument("--data", required=True, help="offline dataset (.h5)")
    p.add_argument("--cache-dir", default="gap_cache", help="latent cache directory")
    p.add_argument("--test-ratio", type=float, default=0.1,
                   help="fraction of episodes held out for eval (0 = use all for training)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-blocks", type=int, default=3, help="number of action blocks predicted")
    p.add_argument("--num-groups", type=int, default=6, help="latent groups for cross-attention")
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=3, help="MLP depth")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", default="gap_weights.pt")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. 加载 LeWM
    print(f"\n[1/3] Loading {args.ckpt} ...")
    lewm = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    # 2. 打开数据（直接 h5py，避免列名/格式问题）
    print(f"\n[2/3] Opening {args.data} ...")
    import h5py
    with h5py.File(args.data, "r") as f:
        raw_dim = int(np.asarray(f["action"][0]).shape[-1])
    print(f"  raw action_dim = {raw_dim}")

    # 构建/加载 latent 缓存
    ep_idx, lat_path, act_path = build_latent_cache(
        lewm.encoder, args.data, device, raw_dim, args.cache_dir,
        test_ratio=args.test_ratio)

    # 3. 训练
    frameskip = 5   # LeWM predictor 按 5 帧动作块工作
    model_a_dim = raw_dim * frameskip
    print(f"\n[3/3] Training GapActor "
          f"(blocks={args.num_blocks}, block_dim={model_a_dim}, "
          f"groups={args.num_groups}, hidden={args.hidden_dim}, "
          f"layers={args.num_layers}) ...")

    actor = GapActor(
        latent_dim=192, action_dim=model_a_dim, num_blocks=args.num_blocks,
        num_groups=args.num_groups, hidden_dim=args.hidden_dim,
        num_heads=args.num_heads, num_layers=args.num_layers,
    )

    train_ds = LatentDataset(ep_idx, lat_path, act_path, latent_dim=192,
                             action_dim=raw_dim, frameskip=frameskip,
                             num_blocks=args.num_blocks)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size,
                                         shuffle=False, collate_fn=collate,
                                         num_workers=0, pin_memory=True)
    actor = train(actor, loader, num_epochs=args.epochs, lr=args.lr, device=device)

    # 保存 config + 权重，方便 eval 直接重建
    config = dict(
        latent_dim=192, action_dim=model_a_dim, num_blocks=args.num_blocks,
        num_groups=args.num_groups, hidden_dim=args.hidden_dim,
        num_heads=args.num_heads, num_layers=args.num_layers,
    )
    torch.save({"config": config, "state": actor.state_dict()}, args.output)
    print(f"\nSaved -> {args.output}")
