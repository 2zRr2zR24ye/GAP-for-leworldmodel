"""
GAP 评估脚本 —— 一个 pipeline 评估两种 policy:

  * GAP (method=gap)   本文方法：GapActor 一次前向直接输出动作块（实时推理）
  * CEM  (method=cem)  官方 baseline：CEM 规划器（每次重规划做大量预测求最优动作）

两者共用同一个 world、同一批 holdout test episode、同一套评估点采样，
结果写入同一个 result 文件的不同小节，可直接对比。

用法:
    # GAP 方法
    python eval_gap.py --config-name=pusht \
        +lewm_ckpt=/root/autodl-tmp/pusht_lewm_object.ckpt \
        +gap_ckpt=/root/autodl-tmp/le-wm-main/gap_pusht.pt \
        +test_ids=/root/autodl-tmp/le-wm-main/gap_cache_pusht/test_ep_ids.npy \
        eval.dataset_name=/root/autodl-tmp/pusht_expert_train.h5 \
        +method=gap

    # CEM baseline（不需要 gap_ckpt）
    python eval_gap.py --config-name=pusht \
        +lewm_ckpt=/root/autodl-tmp/pusht_lewm_object.ckpt \
        +test_ids=/root/autodl-tmp/le-wm-main/gap_cache_pusht/test_ep_ids.npy \
        eval.dataset_name=/root/autodl-tmp/pusht_expert_train.h5 \
        +method=cem
"""

import os

os.environ["MUJOCO_GL"] = "glfw" if os.name == "nt" else "egl"

import sys
import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

sys.path.insert(0, os.path.dirname(__file__))
from gap import GapActor


# ═══════════════════════════════════════════════════════════
# 预处理 / 数据集
# ═══════════════════════════════════════════════════════════

def img_transform(cfg):
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=cfg.eval.img_size),
    ])


def get_dataset(cfg, dataset_name):
    """直接给 .h5 文件路径最稳；给名字则在 <cache_dir>/datasets/ 下找。"""
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    if Path(dataset_name).is_file():
        return swm.data.HDF5Dataset(
            path=dataset_name,
            keys_to_cache=cfg.dataset.keys_to_cache,
        )
    return swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    return np.array([np.max(step_idx[episode_idx == ep_id]) + 1 for ep_id in episodes])


def build_normalizers(cfg, dataset):
    """为每个非像素列拟合 StandardScaler；goal_* 与 base 列共用同一 scaler。"""
    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ("pixels",):
            continue
        processor = preprocessing.StandardScaler()
        col_data = dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor
        if col != "action":
            process[f"goal_{col}"] = process[col]
    return process


# ═══════════════════════════════════════════════════════════
# GAP policy —— 接口与 swm.policy.WorldModelPolicy 一致
# ═══════════════════════════════════════════════════════════

class GapPolicy(swm.policy.BasePolicy):
    """
    编码当前帧 + goal 的 latent，调用一次 actor(z_t, z_goal, h)，
    把返回的第一个动作块逐帧执行，每 frameskip 步重新规划。
    h = 剩余动作块数。

    预处理走官方 BasePolicy._prepare_info（和 WorldModelPolicy 一样），
    因为 world.infos 的 pixels/goal 带前导 (n, t, ...) 时间维；
    _prepare_info 之后张量是 (n, t, 3, 224, 224)，当前帧取最后时间步 [:, -1]。
    """

    def __init__(self, lewm, actor, process, transform, eval_budget=50,
                 raw_dim=None, frameskip=5, device="cuda", recompute_goal=False):
        super().__init__()
        self.encoder = lewm.encoder.to(device).eval()
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.actor = actor.to(device).eval()
        self.process = process
        self.transform = transform
        self.eval_budget = eval_budget
        self.device = device
        self.action_block = frameskip
        self.raw_dim = raw_dim
        self.num_blocks = actor.num_blocks
        # 公平计时开关：True = 每次 _plan 都重算 goal 嵌入（和 CEM 每迭代都
        # encode goal 对齐）；False = 缓存 goal 嵌入（每 episode 只算 1 次）。
        self.recompute_goal = recompute_goal
        self._step_counters = None
        self._goal_latent = None
        self._action_buffer = None
        print(f"  [policy] raw_dim={raw_dim}  frameskip={frameskip}  "
              f"blocks={self.num_blocks}  eval_budget={eval_budget}")

    def set_env(self, env):
        n_envs = getattr(env, "num_envs", 1)
        self._step_counters = np.zeros(n_envs, dtype=np.int32)
        self._goal_latent = None
        self._action_buffer = [None] * n_envs

    @torch.no_grad()
    def _encode(self, obs_pix):
        return self.encoder(obs_pix, interpolate_pos_encoding=True).last_hidden_state[:, 0]

    @torch.no_grad()
    def _plan(self, obs_pix, indices, goal_pix=None):
        """编码当前帧，调 actor，返回第一个动作块。"""
        z_t = self._encode(obs_pix)

        remaining_blocks = np.maximum(
            1, np.ceil((self.eval_budget - self._step_counters[indices]) / self.action_block))
        h = torch.tensor(remaining_blocks, device=self.device).long()

        if self.recompute_goal:
            z_goal = self._encode(goal_pix)          # 和 CEM 每迭代 encode goal 对齐
        else:
            z_goal = self._goal_latent[list(np.atleast_1d(indices))]

        a = self.actor(z_t, z_goal, h)                                  # (n, blocks*block_dim)
        return a[:, :self.raw_dim * self.action_block]                  # 只取第一个块

    def get_action(self, info_dict, **kwargs):
        # 官方预处理：把 (n, t, H, W, C) 的 pixels/goal 转成 (n, t, 3, 224, 224)
        info = self._prepare_info(info_dict)
        n_envs = info["pixels"].shape[0]

        flush = info.pop("_needs_flush", None)
        if flush is not None and self._step_counters is not None:
            for i in range(n_envs):
                if flush[i]:
                    self._step_counters[i] = 0
                    self._action_buffer[i] = None
            if flush.any():
                self._goal_latent = None
        if self._step_counters is None or self._step_counters.shape[0] != n_envs:
            self._step_counters = np.zeros(n_envs, dtype=np.int32)
            self._goal_latent = None
            self._action_buffer = [None] * n_envs

        # 当前帧 = 时间维最后一帧（goal 对 t 广播，取任意一帧均可）
        obs = info["pixels"][:, -1].to(self.device)     # (n, 3, 224, 224)
        goal = info.get("goal", info["pixels"])[:, -1].to(self.device)

        if not self.recompute_goal:
            if self._goal_latent is None or self._goal_latent.shape[0] != n_envs:
                self._goal_latent = self._encode(goal)

        # 每 frameskip 步重规划：动作块用完了就再规划一次
        need_plan = np.array([
            self._action_buffer[i] is None or len(self._action_buffer[i]) == 0
            for i in range(n_envs)
        ])

        if need_plan.any():
            plan_idx = np.where(need_plan)[0]
            a_block = self._plan(obs[plan_idx], plan_idx, goal[plan_idx]).cpu().numpy()
            for j, idx in enumerate(plan_idx):
                self._action_buffer[idx] = [
                    a_block[j, k*self.raw_dim:(k+1)*self.raw_dim]
                    for k in range(self.action_block)
                ]

        actions = np.stack([self._action_buffer[i].pop(0) for i in range(n_envs)])
        self._step_counters += 1
        return actions


# ═══════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════

@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    method = str(cfg.get("method", "gap")).strip().lower()
    assert method in ("gap", "cem"), f"method 必须是 'gap' 或 'cem'，得到 {method!r}"

    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"

    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    transform = {"pixels": img_transform(cfg), "goal": img_transform(cfg)}
    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(dataset.get_col_data(col_name), return_index=True)
    process = build_normalizers(cfg, dataset)

    # ── 加载 frozen LeWM 世界模型 ──
    lewm_path = cfg.get("lewm_ckpt", "lewm_object.ckpt")
    print(f"Loading LeWM: {lewm_path}")
    lewm = torch.load(lewm_path, map_location="cpu", weights_only=False)
    lewm = lewm.to("cuda").eval()
    for p in lewm.parameters():
        p.requires_grad = False
    lewm.interpolate_pos_encoding = True

    raw_dim = int(np.asarray(dataset.get_row_data(0)["action"]).shape[-1])
    frameskip = int(cfg.plan_config.action_block)

    # ── 按 method 构建 policy ──
    if method == "gap":
        actor_path = cfg.get("gap_ckpt", "gap_weights.pt")
        print(f"Loading GAP actor: {actor_path}")
        ckpt = torch.load(actor_path, map_location="cpu")
        actor = GapActor(**ckpt["config"])
        actor.load_state_dict(ckpt["state"])
        print(f"  [model] blocks={actor.num_blocks}, action_dim={actor.action_dim}, "
              f"groups={actor.num_groups}, hidden={actor.hidden_dim}")
        print(f"  dataset raw action_dim = {raw_dim}, frameskip = {frameskip}")
        policy = GapPolicy(lewm, actor, process, transform,
                           eval_budget=cfg.eval.eval_budget, raw_dim=raw_dim,
                           frameskip=frameskip)
    else:
        config = swm.PlanConfig(**cfg.plan_config)
        solver = hydra.utils.instantiate(cfg.solver, model=lewm)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform)
        print(f"  [policy] CEM solver: n_steps={solver.n_steps}, "
              f"samples={solver.num_samples}, topk={solver.topk}, "
              f"horizon={cfg.plan_config.horizon}")

    # ── 采样评估点 ──
    results_path = Path(swm.data.utils.get_cache_dir(), "gap_eval")
    results_path.mkdir(parents=True, exist_ok=True)

    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)])

    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(f"{valid_mask.sum()} valid starting points found for evaluation.")

    # 限制在 episode 级 holdout 的 test episode 上评估
    test_ids_path = None
    if cfg.get("test_ids"):
        _p = Path(str(cfg.test_ids))
        if _p.exists():
            test_ids_path = _p
        else:
            print(f"  [warn] test_ids not found: {_p}")
    if test_ids_path is None:
        _base = Path(str(cfg.get("cache_dir") or os.environ.get("SPT_CACHE_DIR") or "."))
        for _name in ("gap_cache_pusht", "gap_cache"):
            _cand = _base / _name
            if (_cand / "test_ep_ids.npy").exists():
                test_ids_path = _cand / "test_ep_ids.npy"
                break
    if test_ids_path is not None and test_ids_path.exists():
        test_ep_ids = set(np.load(test_ids_path).tolist())
        ep_of_row = dataset.get_col_data(col_name)
        test_mask = np.array([e in test_ep_ids for e in ep_of_row])
        n_before = valid_mask.sum()
        valid_indices = np.nonzero(valid_mask & test_mask)[0]
        print(f"  holdout: restricted to {len(test_ep_ids)} test episodes, "
              f"{n_before} -> {len(valid_indices)} valid points")
    else:
        print("  [warn] test_ep_ids.npy not found - evaluating on ALL episodes (may leak)")

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False)
    random_episode_indices = np.sort(valid_indices[random_episode_indices])
    print(random_episode_indices)

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]
    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    world.set_policy(policy)

    start_time = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video=results_path,
    )
    end_time = time.time()

    print(metrics)

    header = "==== GAP EVAL ====" if method == "gap" else "==== CEM EVAL ===="
    results_file = results_path / cfg.output.filename
    with results_file.open("a") as f:
        f.write("\n")
        f.write(header + "\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write(f"\nlewm_ckpt: {lewm_path}\n")
        if method == "gap":
            f.write(f"gap_ckpt: {actor_path}\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")


if __name__ == "__main__":
    run()
