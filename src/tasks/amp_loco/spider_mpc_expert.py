"""Online MPC expert used as an AMP-style action prior.

The expert never writes actions into the environment. It returns action-space
samples that can be compared against the policy by an adversarial discriminator.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch

from src.tasks.amp_loco.mdp.events import MotionResetManager


@dataclass
class MpcExpertResult:
    expert_actions: torch.Tensor
    mask: torch.Tensor
    info: dict[str, float]


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _sigmoid_progress(progress: float, k: float = 8.0) -> float:
    p = min(max(float(progress), 0.0), 1.0)
    raw = 1.0 / (1.0 + math.exp(-k * (p - 0.5)))
    raw_min = 1.0 / (1.0 + math.exp(k * 0.5))
    raw_max = 1.0 / (1.0 + math.exp(-k * 0.5))
    return (raw - raw_min) / (raw_max - raw_min)


class SpiderMpcExpert:
    """Produces G1 raw actions from Spider MPC or a reference fallback."""

    def __init__(self, env: Any, cfg: Any, device: str | torch.device) -> None:
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env
        self.cfg = cfg
        self.device = torch.device(device)
        self.num_envs = int(env.num_envs)
        self.num_actions = int(env.num_actions)
        self.enabled = bool(_cfg_get(cfg, "enabled", False))
        self.query_stride = max(int(_cfg_get(cfg, "query_stride", 1)), 1)
        self.max_envs = int(_cfg_get(cfg, "max_envs", 1))
        self.action_clip = float(_cfg_get(cfg, "action_clip", 10.0))
        self.reward_decay_steps = int(_cfg_get(cfg, "reward_decay_steps", 0))
        self.min_reward_scale = float(_cfg_get(cfg, "min_reward_scale", 1.0))
        self.motion_dir = str(_cfg_get(cfg, "motion_dir", ""))
        self.use_spider = bool(_cfg_get(cfg, "use_spider", False))
        self.strict_spider = bool(_cfg_get(cfg, "strict_spider", False))
        self._default_joint_pos: torch.Tensor | None = None
        self._action_scale: torch.Tensor | None = None
        self._last_expert_actions: torch.Tensor | None = None
        self._last_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_query_step = -1
        self._spider_prior = None
        self._spider_failed = False

        if self.enabled:
            self._resolve_action_space()
            self._try_init_spider()

    @property
    def feature_dim(self) -> int:
        return self.num_actions

    def reward_scale(self) -> float:
        if self.reward_decay_steps <= 0:
            return 1.0
        step = float(getattr(self.env, "common_step_counter", 0))
        progress = step / float(self.reward_decay_steps)
        decay = 1.0 - _sigmoid_progress(progress)
        return self.min_reward_scale + (1.0 - self.min_reward_scale) * decay

    def query(self, policy_actions: torch.Tensor) -> MpcExpertResult | None:
        if not self.enabled:
            return None

        policy_actions = self._sanitize_actions(policy_actions)
        current_step = int(getattr(self.env, "common_step_counter", 0))
        if (
            self._last_expert_actions is not None
            and self._last_mask.any()
            and current_step % self.query_stride != 0
        ):
            return MpcExpertResult(
                expert_actions=self._last_expert_actions.clone(),
                mask=self._last_mask.clone(),
                info={"query_skipped": 1.0, "reward_scale": self.reward_scale()},
            )

        result = self._query_spider(policy_actions)
        if result is None:
            result = self._query_reference(policy_actions)
        if result is None or not result.mask.any():
            return None

        self._last_expert_actions = result.expert_actions.detach()
        self._last_mask = result.mask.detach()
        self._last_query_step = current_step
        result.info.setdefault("reward_scale", self.reward_scale())
        return result

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        if self._last_expert_actions is not None:
            self._last_expert_actions[env_ids] = 0.0
        self._last_mask[env_ids] = False
        prior = self._spider_prior
        if prior is not None and hasattr(prior, "reset_envs"):
            prior.reset_envs(env_ids.to(self.device))

    def _query_spider(self, policy_actions: torch.Tensor) -> MpcExpertResult | None:
        if not self.use_spider or self._spider_prior is None or self._spider_failed:
            return None
        try:
            result = self._spider_prior.step(policy_actions)
        except Exception:
            self._spider_failed = True
            if self.strict_spider:
                raise
            return None
        if result is None:
            return None

        expert_actions = self._sanitize_actions(result.raw_action)
        mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        if hasattr(self._spider_prior, "_active_prior_mask"):
            try:
                mask = self._spider_prior._active_prior_mask().to(self.device)
            except Exception:
                mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        info = {f"spider/{key}": float(value) for key, value in result.info.items()}
        info["source_spider"] = 1.0
        return MpcExpertResult(expert_actions=expert_actions, mask=mask, info=info)

    def _query_reference(self, policy_actions: torch.Tensor) -> MpcExpertResult | None:
        env_ids = self._active_env_ids()
        if env_ids.numel() == 0:
            return None

        horizon_dt = float(getattr(self.env, "step_dt", 0.02))
        ref = MotionResetManager.get().get_reference_horizon(
            self.env,
            env_ids=env_ids,
            horizon_steps=2,
            dt=horizon_dt,
            motion_dir=self.motion_dir or None,
        )
        if ref is None:
            return None

        target_joint_pos = ref["joint_pos"][:, 1, :].to(self.device)
        expert_subset = self._joint_pos_to_raw_action(target_joint_pos, env_ids)
        expert_actions = policy_actions.clone()
        expert_actions[env_ids] = expert_subset
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        mask[env_ids] = ref["valid"].to(self.device)
        return MpcExpertResult(
            expert_actions=self._sanitize_actions(expert_actions),
            mask=mask,
            info={"source_reference_fallback": 1.0},
        )

    def _try_init_spider(self) -> None:
        if not self.use_spider:
            return
        try:
            from src.tasks.amp_loco.spider_mpc_prior import SpiderMpcPrior

            self._spider_prior = SpiderMpcPrior.create(
                wbc_env=_MjlabSpiderEnvAdapter(self.env, self.cfg, self.device),
                prior_cfg=self.cfg,
            )
            if self._spider_prior is None:
                self.use_spider = False
        except Exception:
            self.use_spider = False
            self._spider_failed = True
            if self.strict_spider:
                raise

    def _active_env_ids(self) -> torch.Tensor:
        ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if self.max_envs > 0:
            ids = ids[: min(self.max_envs, self.num_envs)]
        return ids

    def _joint_pos_to_raw_action(self, joint_pos: torch.Tensor, env_ids: torch.Tensor) -> torch.Tensor:
        default = self._default_joint_pos
        scale = self._action_scale
        if default is None or scale is None:
            self._resolve_action_space()
            default = self._default_joint_pos
            scale = self._action_scale
        assert default is not None
        assert scale is not None

        if default.dim() == 2:
            default = default[env_ids]
        else:
            default = default.unsqueeze(0).expand_as(joint_pos)
        if scale.dim() == 2:
            scale = scale[env_ids]
        else:
            scale = scale.unsqueeze(0).expand_as(joint_pos)
        return (joint_pos - default) / scale.abs().clamp_min(1.0e-6)

    def _resolve_action_space(self) -> None:
        robot = self.env.scene["robot"]
        default_joint_pos = _default_joint_pos_from_env(self.env, self.num_actions, self.device)
        self._default_joint_pos = default_joint_pos

        scale = _action_scale_from_env(self.env, self.num_actions, self.device, default_joint_pos)
        self._action_scale = scale.abs().clamp_min(1.0e-6)

    def _sanitize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        clip = self.action_clip
        if not math.isfinite(clip) or clip <= 0.0:
            clip = 10.0
        actions = torch.nan_to_num(
            actions.to(self.device, dtype=torch.float32),
            nan=0.0,
            posinf=clip,
            neginf=-clip,
        )
        return torch.clamp(actions, -clip, clip)


class _MjlabSpiderEnvAdapter:
    """Small compatibility shim for the Spider prior ported from WBC_Humanoid."""

    def __init__(self, env: Any, cfg: Any, device: torch.device) -> None:
        self._env = env
        self._prior_cfg = cfg
        self.device = device
        self.num_envs = int(env.num_envs)
        self.num_dof = int(env.num_actions)
        self.dt = float(getattr(env, "step_dt", 0.02))
        sim_cfg = getattr(getattr(env, "cfg", None), "sim", None)
        mujoco_cfg = getattr(sim_cfg, "mujoco", None)
        self.sim_dt = float(getattr(mujoco_cfg, "timestep", self.dt))
        self.default_dof_pos = _default_joint_pos_from_env(env, self.num_dof, device)
        self.action_scale = _action_scale_from_env(env, self.num_dof, device, self.default_dof_pos)
        self.env_origins = env.scene.env_origins
        self.config = _SpiderCompatConfig(cfg)
        self.simulator = _SpiderCompatSimulator(env)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)


class _SpiderCompatConfig:
    def __init__(self, cfg: Any) -> None:
        self.robot = _SpiderCompatRobot(cfg)
        self.simulator = _SpiderCompatSimulatorConfig()


class _SpiderCompatRobot:
    def __init__(self, cfg: Any) -> None:
        self.asset = type("Asset", (), {"robot_type": _cfg_get(cfg, "robot_type", "g1")})()
        self.control = type("Control", (), {"action_clip_value": _cfg_get(cfg, "action_clip", 10.0)})()
        self.left_foot_name = _cfg_get(cfg, "left_foot_name", "left_ankle_roll_link")
        self.right_foot_name = _cfg_get(cfg, "right_foot_name", "right_ankle_roll_link")


class _SpiderCompatSimulatorConfig:
    config = type("Config", (), {"name": "mjlab"})()


class _SpiderCompatSimulator:
    def __init__(self, env: Any) -> None:
        self._env = env
        self.sim = getattr(env, "sim", None)
        if self.sim is None:
            self.sim = getattr(env, "simulation", None)
        self.mj_model = getattr(self.sim, "mj_model", None) if self.sim is not None else None

    @property
    def robot_root_states(self) -> torch.Tensor:
        return _root_states(self._env.scene["robot"].data)

    @property
    def dof_pos(self) -> torch.Tensor:
        return self._env.scene["robot"].data.joint_pos

    @property
    def dof_vel(self) -> torch.Tensor:
        return self._env.scene["robot"].data.joint_vel


def _root_states(data: Any) -> torch.Tensor:
    root_pos = data.root_link_pos_w
    root_quat = data.root_link_quat_w
    root_lin_vel = data.root_link_lin_vel_w
    root_ang_vel = data.root_link_ang_vel_w
    return torch.cat([root_pos, root_quat, root_lin_vel, root_ang_vel], dim=-1)


def _default_joint_pos_from_env(env: Any, num_actions: int, device: torch.device) -> torch.Tensor:
    robot = env.scene["robot"]
    default_joint_pos = getattr(robot.data, "default_joint_pos", None)
    if default_joint_pos is None:
        default_joint_pos = torch.zeros(int(env.num_envs), num_actions, device=device)
    default_joint_pos = default_joint_pos.to(device, dtype=torch.float32)
    if default_joint_pos.dim() == 2 and default_joint_pos.shape[1] != num_actions:
        default_joint_pos = default_joint_pos[:, :num_actions]
    elif default_joint_pos.dim() == 1 and default_joint_pos.numel() != num_actions:
        default_joint_pos = default_joint_pos[:num_actions]
    return default_joint_pos


def _action_scale_from_env(
    env: Any,
    num_actions: int,
    device: torch.device,
    default_joint_pos: torch.Tensor,
) -> torch.Tensor:
    runtime_scale = _runtime_action_term_tensor(env, ("scale", "_scale", "action_scale", "_action_scale"), device)
    if runtime_scale is not None:
        return _trim_action_tensor(runtime_scale, num_actions)

    actions_cfg = getattr(getattr(env, "cfg", None), "actions", {})
    action_cfg = actions_cfg.get("joint_pos", None) if hasattr(actions_cfg, "get") else None
    scale_cfg = getattr(action_cfg, "scale", 1.0)
    robot = env.scene["robot"]
    joint_names = list(getattr(robot, "joint_names", ()) or getattr(getattr(robot, "data", None), "joint_names", ()))
    if isinstance(scale_cfg, dict):
        try:
            import re

            values = torch.ones(num_actions, device=device, dtype=torch.float32)
            for idx, joint_name in enumerate(joint_names[:num_actions]):
                for pattern, value in scale_cfg.items():
                    if re.fullmatch(pattern, joint_name):
                        values[idx] = float(value)
                        break
            return values
        except Exception:
            return torch.ones_like(default_joint_pos)
    if isinstance(scale_cfg, torch.Tensor):
        scale = scale_cfg.to(device, dtype=torch.float32)
    elif isinstance(scale_cfg, (tuple, list)):
        scale = torch.tensor(scale_cfg, device=device, dtype=torch.float32)
    else:
        scale = torch.full_like(default_joint_pos, float(scale_cfg))
    return _trim_action_tensor(scale, num_actions)


def _runtime_action_term_tensor(
    env: Any,
    names: tuple[str, ...],
    device: torch.device,
) -> torch.Tensor | None:
    manager = getattr(env, "action_manager", None)
    if manager is None:
        return None
    terms = getattr(manager, "_terms", None) or getattr(manager, "terms", None)
    candidates = []
    if isinstance(terms, dict):
        candidates.extend(terms.values())
        if "joint_pos" in terms:
            candidates.insert(0, terms["joint_pos"])
    for attr in ("_action_terms", "action_terms"):
        extra_terms = getattr(manager, attr, None)
        if isinstance(extra_terms, dict):
            candidates.extend(extra_terms.values())
    for term in candidates:
        for name in names:
            value = getattr(term, name, None)
            if isinstance(value, torch.Tensor):
                return value.to(device, dtype=torch.float32)
    return None


def _trim_action_tensor(value: torch.Tensor, num_actions: int) -> torch.Tensor:
    if value.dim() == 2 and value.shape[1] != num_actions:
        return value[:, :num_actions]
    if value.dim() == 1 and value.numel() != num_actions:
        return value[:num_actions]
    return value
