"""Spider MPC prior adapted to AMP_mjlab motion-reset references."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import mujoco
import numpy as np
import torch

from src.tasks.amp_loco.mdp.events import MotionResetManager
from src.vendor.spider.config import (
    Config as SpiderConfig,
    compute_noise_schedule,
    compute_steps,
)
from src.vendor.spider.interp import get_slice
from src.vendor.spider.mjwp_helpers import (
    build_env_params_list,
    compute_reference_contact_positions,
    extend_reference_data_for_rewards,
)
from src.vendor.spider.optimizers.sampling import (
    make_optimize_fn,
    make_optimize_once_fn,
    make_rollout_fn,
)
from src.vendor.spider.simulators.mjwp import (
    copy_sample_state,
    get_reward,
    get_terminal_reward,
    get_terminate,
    get_trace,
    load_env_params,
    load_state,
    save_env_params,
    save_state,
    setup_env_from_mj_model,
    step_env,
    sync_env_mujoco,
)


@dataclass
class SpiderPriorResult:
    raw_action: torch.Tensor
    beta: float
    info: dict[str, float]


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _resolve_mj_object_id(
    mj_model: mujoco.MjModel,
    obj_type: mujoco.mjtObj,
    name: str,
) -> tuple[int, str | None]:
    if not name:
        return -1, None
    obj_id = int(mujoco.mj_name2id(mj_model, obj_type, name))
    if obj_id != -1:
        return obj_id, name

    count_attr = {
        mujoco.mjtObj.mjOBJ_BODY: "nbody",
        mujoco.mjtObj.mjOBJ_SITE: "nsite",
    }.get(obj_type)
    if count_attr is None:
        return -1, None

    basename = str(name).rsplit("/", 1)[-1]
    matches: list[tuple[int, str]] = []
    for candidate_id in range(int(getattr(mj_model, count_attr, 0))):
        candidate_name = mujoco.mj_id2name(mj_model, obj_type, candidate_id)
        if candidate_name is None:
            continue
        if candidate_name.rsplit("/", 1)[-1] == basename:
            matches.append((candidate_id, candidate_name))
    if not matches:
        return -1, None
    if len(matches) == 1:
        return matches[0]
    preferred = f"robot/{basename}"
    for candidate_id, candidate_name in matches:
        if candidate_name == preferred:
            return candidate_id, candidate_name
    return matches[0]


class SpiderMpcPrior:
    """Runs Spider's MJWP optimizer and returns raw G1 action samples."""

    def __init__(self, *, wbc_env: Any, prior_cfg: Any, mj_model: mujoco.MjModel) -> None:
        self.wbc_env = wbc_env
        self.device = torch.device(wbc_env.device)
        self.num_envs = int(wbc_env.num_envs)
        self.default_dof_pos = wbc_env.default_dof_pos.detach()
        self.action_scale = wbc_env.action_scale.detach()
        self.action_clip_value = float(wbc_env.config.robot.control.action_clip_value)
        self.guidance_action_clip = float(_cfg_get(prior_cfg, "guidance_action_clip", self.action_clip_value))
        if not np.isfinite(self.guidance_action_clip) or self.guidance_action_clip <= 0.0:
            self.guidance_action_clip = self.action_clip_value
        self.guidance_state_clip = float(_cfg_get(prior_cfg, "guidance_state_clip", 1.0e4))
        self.query_stride = max(int(_cfg_get(prior_cfg, "query_stride", 1)), 1)
        self.max_envs = int(_cfg_get(prior_cfg, "max_envs", 1))
        self.fallback_to_reference_ctrl = bool(_cfg_get(prior_cfg, "fallback_to_reference_ctrl", True))

        self.config = self._build_spider_config(prior_cfg, mj_model)
        self.ctrl_min, self.ctrl_max = self._make_guidance_ctrl_bounds(mj_model)
        self.config.ctrl_min = self.ctrl_min
        self.config.ctrl_max = self.ctrl_max
        self.env = None
        self.viewer_model = None
        self.viewer_data = None
        self.optimize = None
        self._warm_plans: dict[int, torch.Tensor] = {}
        self._last_raw_plans: dict[int, torch.Tensor] = {}
        self._last_prior_raw: torch.Tensor | None = None
        self._last_query_steps = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._last_prior_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._validate_model_action_dims(mj_model)

    @classmethod
    def create(cls, *, wbc_env: Any, prior_cfg: Any) -> "SpiderMpcPrior | None":
        mj_model = _resolve_mujoco_model(wbc_env)
        if mj_model is None:
            return None
        return cls(wbc_env=wbc_env, prior_cfg=prior_cfg, mj_model=mj_model)

    def _build_spider_config(self, prior_cfg: Any, mj_model: mujoco.MjModel) -> SpiderConfig:
        env = self.wbc_env
        cfg = SpiderConfig()
        cfg.robot_type = str(_cfg_get(prior_cfg, "robot_type", env.config.robot.asset.robot_type))
        cfg.embodiment_type = str(_cfg_get(prior_cfg, "embodiment_type", "humanoid"))
        cfg.simulator = "mjwp"
        cfg.device = str(_cfg_get(prior_cfg, "device", self.device))
        cfg.sim_dt = float(_cfg_get(prior_cfg, "sim_dt", env.sim_dt))
        cfg.ctrl_dt = float(_cfg_get(prior_cfg, "ctrl_dt", env.dt))
        cfg.ref_dt = float(_cfg_get(prior_cfg, "ref_dt", env.dt))
        cfg.horizon = float(_cfg_get(prior_cfg, "horizon", 0.4))
        cfg.knot_dt = float(_cfg_get(prior_cfg, "knot_dt", cfg.ctrl_dt))
        cfg.trace_dt = float(_cfg_get(prior_cfg, "trace_dt", cfg.sim_dt))
        cfg.num_samples = int(_cfg_get(prior_cfg, "num_samples", 1024))
        cfg.temperature = float(_cfg_get(prior_cfg, "temperature", 0.6))
        cfg.max_num_iterations = int(_cfg_get(prior_cfg, "max_num_iterations", 8))
        cfg.improvement_threshold = float(_cfg_get(prior_cfg, "improvement_threshold", 0.0))
        cfg.improvement_check_steps = int(_cfg_get(prior_cfg, "improvement_check_steps", 1))
        cfg.use_torch_compile = bool(_cfg_get(prior_cfg, "use_torch_compile", False))
        cfg.first_ctrl_noise_scale = float(_cfg_get(prior_cfg, "first_ctrl_noise_scale", 0.3))
        cfg.last_ctrl_noise_scale = float(_cfg_get(prior_cfg, "last_ctrl_noise_scale", 0.6))
        cfg.final_noise_scale = float(_cfg_get(prior_cfg, "final_noise_scale", 0.1))
        cfg.exploit_ratio = float(_cfg_get(prior_cfg, "exploit_ratio", 0.01))
        cfg.exploit_noise_scale = float(_cfg_get(prior_cfg, "exploit_noise_scale", 0.01))
        cfg.joint_noise_scale = float(_cfg_get(prior_cfg, "joint_noise_scale", 0.15))
        cfg.pos_noise_scale = float(_cfg_get(prior_cfg, "pos_noise_scale", 0.03))
        cfg.rot_noise_scale = float(_cfg_get(prior_cfg, "rot_noise_scale", 0.03))
        cfg.base_pos_rew_scale = float(_cfg_get(prior_cfg, "base_pos_rew_scale", 1.0))
        cfg.base_rot_rew_scale = float(_cfg_get(prior_cfg, "base_rot_rew_scale", 0.3))
        cfg.joint_rew_scale = float(_cfg_get(prior_cfg, "joint_rew_scale", 0.003))
        cfg.pos_rew_scale = float(_cfg_get(prior_cfg, "pos_rew_scale", 1.0))
        cfg.rot_rew_scale = float(_cfg_get(prior_cfg, "rot_rew_scale", 0.3))
        cfg.vel_rew_scale = float(_cfg_get(prior_cfg, "vel_rew_scale", 0.0001))
        cfg.terminal_rew_scale = float(_cfg_get(prior_cfg, "terminal_rew_scale", 1.0))
        cfg.contact_rew_scale = float(_cfg_get(prior_cfg, "contact_rew_scale", 0.0))
        cfg.com_tracking_rew_scale = float(_cfg_get(prior_cfg, "com_tracking_rew_scale", 0.0))
        cfg.com_vel_tracking_rew_scale = float(_cfg_get(prior_cfg, "com_vel_tracking_rew_scale", 0.0))
        cfg.com_angmom_tracking_rew_scale = float(_cfg_get(prior_cfg, "com_angmom_tracking_rew_scale", 0.0))
        cfg.foot_flat_rew_scale = float(_cfg_get(prior_cfg, "foot_flat_rew_scale", 0.0))
        cfg.nconmax_per_env = int(_cfg_get(prior_cfg, "nconmax_per_env", 100))
        cfg.njmax_per_env = int(_cfg_get(prior_cfg, "njmax_per_env", 350))
        cfg.num_dr = int(_cfg_get(prior_cfg, "num_dr", 1))
        cfg.pair_margin_range = tuple(_cfg_get(prior_cfg, "pair_margin_range", (-0.005, 0.005)))
        cfg.xy_offset_range = tuple(_cfg_get(prior_cfg, "xy_offset_range", (0.0, 0.0)))
        cfg.terminate_resample = bool(_cfg_get(prior_cfg, "terminate_resample", False))
        cfg.base_pos_threshold = float(_cfg_get(prior_cfg, "base_pos_threshold", 0.6))
        cfg.base_rot_threshold = float(_cfg_get(prior_cfg, "base_rot_threshold", 0.6))
        cfg.object_pos_threshold = float(_cfg_get(prior_cfg, "object_pos_threshold", 0.1))
        cfg.object_rot_threshold = float(_cfg_get(prior_cfg, "object_rot_threshold", 0.3))
        cfg.show_viewer = False
        cfg.wait_on_finish = False
        cfg.save_video = False
        cfg.save_info = False
        cfg.save_rerun = False
        cfg.save_metrics = False
        cfg.save_config = False
        cfg.nq_obj = 0
        cfg.nq = int(mj_model.nq)
        cfg.nv = int(mj_model.nv)
        cfg.nu = int(mj_model.nu)
        cfg.npair = int(mj_model.npair)

        contact_body_names = [
            str(name)
            for name in _cfg_get(
                prior_cfg,
                "contact_body_names",
                [env.config.robot.left_foot_name, env.config.robot.right_foot_name],
            )
            if name
        ]
        contact_body_ids = []
        resolved_contact_body_names = []
        for body_name in contact_body_names:
            body_id, resolved_name = _resolve_mj_object_id(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if body_id != -1:
                contact_body_ids.append(body_id)
                resolved_contact_body_names.append(resolved_name or body_name)
        cfg.contact_body_names = contact_body_names
        cfg.contact_body_ids = contact_body_ids
        cfg.contact_body_resolved_names = resolved_contact_body_names
        cfg = compute_steps(cfg)
        cfg = compute_noise_schedule(cfg)
        cfg.env_params_list = build_env_params_list(cfg, mj_model)
        return cfg

    def bootstrap(self) -> None:
        mj_model = _resolve_mujoco_model(self.wbc_env)
        if mj_model is None:
            raise RuntimeError("Spider MPC prior cannot resolve a MuJoCo model.")
        ref_data = self._make_reference_data(env_ids=None)
        self.env = setup_env_from_mj_model(self.config, mj_model, ref_data)
        self.viewer_model = self.env.model_cpu
        self.viewer_data = mujoco.MjData(self.viewer_model)
        self.viewer_data.qpos[:] = ref_data[0][0].detach().cpu().numpy()
        self.viewer_data.qvel[:] = ref_data[1][0].detach().cpu().numpy()
        self.viewer_data.ctrl[:] = ref_data[2][0].detach().cpu().numpy()
        mujoco.mj_forward(self.viewer_model, self.viewer_data)
        rollout = make_rollout_fn(
            step_env,
            save_state,
            load_state,
            get_reward,
            get_terminal_reward,
            get_terminate,
            get_trace,
            save_env_params,
            load_env_params,
            copy_sample_state,
        )
        optimize_once = make_optimize_once_fn(rollout)
        self.optimize = make_optimize_fn(optimize_once)
        self._warm_plans = {}
        self._last_raw_plans = {}
        self._last_prior_raw = None
        self._last_query_steps.fill_(-1)
        self._last_prior_mask.zero_()

    def step(self, student_actions: torch.Tensor) -> SpiderPriorResult | None:
        step_start = time.perf_counter()
        current_step = int(getattr(self.wbc_env, "common_step_counter", 0))
        student_actions = self._sanitize_action(student_actions, self.action_clip_value)
        bootstrap_ms = 0.0
        if self.env is None:
            bootstrap_start = time.perf_counter()
            self.bootstrap()
            bootstrap_ms = (time.perf_counter() - bootstrap_start) * 1000.0
        if self.optimize is None or self.env is None:
            return None
        if current_step % self.query_stride != 0:
            cached = self._cached_prior_raw(student_actions, current_step)
            if cached is None:
                return None
            prior_raw, _active_mask, plan_index = cached
            info = {
                "query_skipped": 1.0,
                "cached_plan_index": float(plan_index),
                "step_ms": (time.perf_counter() - step_start) * 1000.0,
                "query_stride": float(self.query_stride),
            }
            if bootstrap_ms > 0.0:
                info["bootstrap_ms"] = bootstrap_ms
            return SpiderPriorResult(prior_raw, 1.0, info)

        env_ids = self._active_env_ids()
        if env_ids.numel() == 0:
            return None

        prior_raw = student_actions.clone()
        infos = []
        query_start = time.perf_counter()
        for env_id in env_ids.tolist():
            ref_data = self._make_reference_data(env_ids=torch.tensor([env_id], device=self.device))
            full_ref_data = extend_reference_data_for_rewards(self.config, self.viewer_model, ref_data)
            qpos, qvel = self._current_qpos_qvel(env_id)
            ctrl_seed = self._seed_ctrls(ref_data[2], env_id, current_step)
            self._reset_env_to_state(qpos, qvel, ctrl_seed[0], self._sim_step(env_id))
            ref_slice = get_slice(full_ref_data, 1, self.config.horizon_steps + 1)
            try:
                plan, info = self.optimize(self.config, self.env, ctrl_seed, ref_slice)
                plan = self._sanitize_ctrls(plan, env_id)
            except Exception:
                if not self.fallback_to_reference_ctrl:
                    raise
                plan = self._sanitize_ctrls(ctrl_seed, env_id)
                info = {"fallback_reference_ctrl": np.array([1.0], dtype=np.float32)}
            self._warm_plans[env_id] = plan.detach()
            raw_plan = self._sanitize_action(self._ctrl_to_raw(plan, env_id), self.guidance_action_clip)
            self._last_raw_plans[env_id] = raw_plan.detach()
            self._last_query_steps[env_id] = current_step
            prior_raw[env_id : env_id + 1] = raw_plan[0].unsqueeze(0)
            self._last_prior_mask[env_id] = True
            infos.append(info)

        self._last_prior_raw = prior_raw.detach()
        info = _mean_info(infos)
        info["query_ms"] = (time.perf_counter() - query_start) * 1000.0
        info["step_ms"] = (time.perf_counter() - step_start) * 1000.0
        info["query_stride"] = float(self.query_stride)
        info["num_samples"] = float(self.config.num_samples)
        if bootstrap_ms > 0.0:
            info["bootstrap_ms"] = bootstrap_ms
        return SpiderPriorResult(prior_raw, 1.0, info)

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        for env_id in env_ids.detach().cpu().tolist():
            self._warm_plans.pop(int(env_id), None)
            self._last_raw_plans.pop(int(env_id), None)
        if env_ids.numel() > 0:
            self._last_query_steps[env_ids] = -1
            self._last_prior_mask[env_ids] = False
        if self._last_prior_raw is not None and env_ids.numel() > 0:
            self._last_prior_raw[env_ids] = 0.0

    def _active_env_ids(self) -> torch.Tensor:
        ids = torch.arange(self.num_envs, device=self.device)
        if self.max_envs > 0:
            ids = ids[: min(self.max_envs, self.num_envs)]
        return ids

    def _active_prior_mask(self) -> torch.Tensor:
        mask = self._last_prior_mask.clone()
        ids = self._active_env_ids()
        active = torch.zeros_like(mask)
        active[ids] = True
        return mask & active

    def _cached_prior_raw(self, student_actions: torch.Tensor, current_step: int) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        prior_raw = student_actions.clone()
        active_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        max_plan_index = 0
        for env_id in self._active_env_ids().detach().cpu().tolist():
            raw = self._raw_plan_action(int(env_id), current_step)
            if raw is None:
                continue
            prior_raw[env_id : env_id + 1] = raw
            active_mask[env_id] = True
            max_plan_index = max(max_plan_index, self._bounded_plan_index(int(env_id), current_step))
        if not torch.any(active_mask):
            return None
        self._last_prior_raw = prior_raw.detach()
        return prior_raw, active_mask, max_plan_index

    def _raw_plan_action(self, env_id: int, current_step: int) -> torch.Tensor | None:
        raw_plan = self._last_raw_plans.get(int(env_id))
        if raw_plan is None or raw_plan.numel() == 0:
            return None
        plan_index = self._bounded_plan_index(env_id, current_step)
        return self._sanitize_action(raw_plan[plan_index : plan_index + 1], self.guidance_action_clip)

    def _bounded_plan_index(self, env_id: int, current_step: int) -> int:
        raw_plan = self._last_raw_plans.get(int(env_id))
        max_index = 0 if raw_plan is None else max(int(raw_plan.shape[0]) - 1, 0)
        last_step = int(self._last_query_steps[env_id].item())
        elapsed_policy_steps = max(current_step - last_step, 0) if last_step >= 0 else 0
        return min(elapsed_policy_steps * max(int(self.config.ctrl_steps), 1), max_index)

    def _sim_step(self, env_id: int) -> int:
        return max(int(round(float(self.wbc_env.episode_length_buf[env_id].item()) * self.wbc_env.dt / self.config.sim_dt)), 0)

    def _make_reference_data(self, env_ids: torch.Tensor | None) -> tuple[torch.Tensor, ...]:
        if env_ids is None:
            env_ids = torch.arange(1, device=self.device)
        horizon = self.config.horizon_steps + self.config.ctrl_steps + 1
        ref = MotionResetManager.get().get_reference_horizon(
            self.wbc_env,
            env_ids=env_ids,
            horizon_steps=horizon,
            dt=float(self.config.sim_dt),
            motion_dir=str(_cfg_get(getattr(self.wbc_env, "_prior_cfg", None), "motion_dir", "")) or None,
        )
        if ref is None:
            raise RuntimeError("Spider MPC prior cannot build a reference horizon from AMP motion reset state.")
        qpos = []
        qvel = []
        ctrl = []
        contacts = []
        contact_pos = []
        for t in range(horizon):
            root_quat_wxyz = ref["root_quat"][:, t, :]
            qpos.append(torch.cat([ref["root_pos"][:, t, :], root_quat_wxyz, ref["joint_pos"][:, t, :]], dim=-1))
            qvel.append(torch.cat([ref["root_lin_vel"][:, t, :], ref["root_ang_vel"][:, t, :], ref["joint_vel"][:, t, :]], dim=-1))
            ctrl.append(ref["joint_pos"][:, t, :])
            contacts.append(torch.zeros((env_ids.numel(), 1), device=self.device))
            contact_pos.append(torch.zeros((env_ids.numel(), 1, 3), device=self.device))
        qpos_ref = torch.cat(qpos, dim=0)
        qvel_ref = torch.cat(qvel, dim=0)
        ctrl_ref = torch.cat(ctrl, dim=0)
        contact_ref = torch.cat(contacts, dim=0)
        contact_pos_ref = torch.cat(contact_pos, dim=0)
        if self.config.contact_rew_scale > 0.0:
            mj_model = _resolve_mujoco_model(self.wbc_env)
            if mj_model is not None:
                contact_pos_ref = compute_reference_contact_positions(mj_model, qpos_ref.to(torch.float32), self.config)
        return self._sanitize_reference_data((qpos_ref, qvel_ref, ctrl_ref, contact_ref, contact_pos_ref))

    def _current_qpos_qvel(self, env_id: int) -> tuple[np.ndarray, np.ndarray]:
        env = self.wbc_env
        root = env.simulator.robot_root_states[env_id]
        qpos = torch.cat([root[0:3], root[3:7], env.simulator.dof_pos[env_id]], dim=-1)
        qvel = torch.cat([root[7:10], root[10:13], env.simulator.dof_vel[env_id]], dim=-1)
        return self._sanitize_qpos(qpos).detach().cpu().numpy(), self._sanitize_qvel(qvel).detach().cpu().numpy()

    def _seed_ctrls(self, ref_ctrl: torch.Tensor, env_id: int, current_step: int) -> torch.Tensor:
        seed = self._sanitize_ctrls(ref_ctrl[: self.config.horizon_steps].clone(), env_id)
        warm_plan = self._warm_plans.get(int(env_id))
        if warm_plan is not None and warm_plan.shape == seed.shape:
            shift_steps = min(
                max(self._warm_shift_steps(env_id, current_step), 0),
                max(warm_plan.shape[0] - 1, 0),
            )
            seed = torch.cat([warm_plan[shift_steps:], warm_plan[-1:].repeat(shift_steps, 1)], dim=0) if shift_steps > 0 else warm_plan
        if seed.shape[0] < self.config.horizon_steps:
            seed = torch.cat([seed, seed[-1:].repeat(self.config.horizon_steps - seed.shape[0], 1)], dim=0)
        return self._sanitize_ctrls(seed.to(self.config.device, dtype=torch.float32), env_id)

    def _warm_shift_steps(self, env_id: int, current_step: int) -> int:
        last_step = int(self._last_query_steps[env_id].item())
        if last_step < 0:
            return 0
        return max(current_step - last_step, 0) * max(int(self.config.ctrl_steps), 1)

    def _reset_env_to_state(self, qpos: np.ndarray, qvel: np.ndarray, ctrl: torch.Tensor, sim_step: int) -> None:
        qpos = self._sanitize_qpos(torch.as_tensor(qpos, device=self.device, dtype=torch.float32)).detach().cpu().numpy()
        qvel = self._sanitize_qvel(torch.as_tensor(qvel, device=self.device, dtype=torch.float32)).detach().cpu().numpy()
        ctrl = self._sanitize_ctrls(ctrl, None)
        self.viewer_data.qpos[:] = qpos
        self.viewer_data.qvel[:] = qvel
        self.viewer_data.ctrl[:] = ctrl.detach().cpu().numpy()
        self.viewer_data.time = float(sim_step) * float(self.config.sim_dt)
        mujoco.mj_forward(self.viewer_model, self.viewer_data)
        sync_env_mujoco(self.config, self.env, self.viewer_data)

    def _ctrl_to_raw(self, ctrl: torch.Tensor, env_id: int) -> torch.Tensor:
        ctrl = self._sanitize_ctrls(ctrl.to(self.device), env_id)
        default = self._expand_dof_like(self._dof_vector(self.default_dof_pos, env_id, like=ctrl), ctrl)
        scale = self._expand_dof_like(self._dof_vector(self.action_scale, env_id, like=ctrl).abs().clamp_min(1.0e-6), ctrl)
        return self._sanitize_action((ctrl - default) / scale, self.guidance_action_clip)

    def _make_guidance_ctrl_bounds(self, mj_model: mujoco.MjModel) -> tuple[torch.Tensor, torch.Tensor]:
        default = self._dof_vector(self.default_dof_pos, None, device=self.device)
        scale = self._dof_vector(self.action_scale, None, device=self.device).abs()
        ctrl_min = default - scale * self.guidance_action_clip
        ctrl_max = default + scale * self.guidance_action_clip
        ctrl_range_np = np.asarray(getattr(mj_model, "actuator_ctrlrange", []), dtype=np.float32)
        ctrl_limited_np = np.asarray(getattr(mj_model, "actuator_ctrllimited", []), dtype=bool)
        if ctrl_range_np.shape == (ctrl_min.numel(), 2) and ctrl_limited_np.shape[0] == ctrl_min.numel():
            model_min = torch.as_tensor(ctrl_range_np[:, 0], device=self.device, dtype=torch.float32)
            model_max = torch.as_tensor(ctrl_range_np[:, 1], device=self.device, dtype=torch.float32)
            limited = torch.as_tensor(ctrl_limited_np, device=self.device, dtype=torch.bool)
            finite_bounds = torch.isfinite(model_min) & torch.isfinite(model_max) & (model_min <= model_max)
            use_model_bounds = limited & finite_bounds
            ctrl_min = torch.where(use_model_bounds, torch.maximum(ctrl_min, model_min), ctrl_min)
            ctrl_max = torch.where(use_model_bounds, torch.minimum(ctrl_max, model_max), ctrl_max)
        return ctrl_min.to(torch.float32), ctrl_max.to(torch.float32)

    def _dof_vector(self, value: torch.Tensor, env_id: int | None, *, like: torch.Tensor | None = None, device: str | torch.device | None = None) -> torch.Tensor:
        vector = value.detach()
        if vector.dim() == 2:
            index = 0 if env_id is None else int(env_id)
            index = min(max(index, 0), vector.shape[0] - 1)
            vector = vector[index]
        if like is not None:
            return vector.to(device=like.device, dtype=like.dtype)
        return vector.to(device=device or self.device, dtype=torch.float32)

    def _expand_dof_like(self, vector: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        shape = [1] * max(target.dim() - 1, 0) + [vector.numel()]
        return vector.reshape(shape).expand_as(target)

    def _sanitize_action(self, action: torch.Tensor, clip_value: float) -> torch.Tensor:
        clip_value = float(clip_value)
        action = torch.nan_to_num(action.to(self.device, dtype=torch.float32), nan=0.0, posinf=clip_value, neginf=-clip_value)
        return torch.clamp(action, -clip_value, clip_value)

    def _sanitize_ctrls(self, ctrl: torch.Tensor, env_id: int | None = None) -> torch.Tensor:
        ctrl = ctrl.to(self.device, dtype=torch.float32)
        fallback = self._expand_dof_like(self._dof_vector(self.default_dof_pos, env_id, like=ctrl), ctrl)
        ctrl = torch.where(torch.isfinite(ctrl), ctrl, fallback)
        ctrl_min = self._expand_dof_like(self.ctrl_min.to(ctrl.device, ctrl.dtype), ctrl)
        ctrl_max = self._expand_dof_like(self.ctrl_max.to(ctrl.device, ctrl.dtype), ctrl)
        return torch.clamp(ctrl, min=ctrl_min, max=ctrl_max)

    def _sanitize_qpos(self, qpos: torch.Tensor) -> torch.Tensor:
        qpos = torch.nan_to_num(qpos.to(self.device, dtype=torch.float32), nan=0.0, posinf=self.guidance_state_clip, neginf=-self.guidance_state_clip)
        qpos = torch.clamp(qpos, -self.guidance_state_clip, self.guidance_state_clip)
        if qpos.shape[-1] >= 7:
            quat = qpos[..., 3:7]
            quat_norm = torch.linalg.norm(quat, dim=-1, keepdim=True)
            identity = torch.zeros_like(quat)
            identity[..., 0] = 1.0
            qpos = qpos.clone()
            qpos[..., 3:7] = torch.where(quat_norm > 1.0e-6, quat / quat_norm.clamp_min(1.0e-6), identity)
        return qpos

    def _sanitize_qvel(self, qvel: torch.Tensor) -> torch.Tensor:
        qvel = torch.nan_to_num(qvel.to(self.device, dtype=torch.float32), nan=0.0, posinf=self.guidance_state_clip, neginf=-self.guidance_state_clip)
        return torch.clamp(qvel, -self.guidance_state_clip, self.guidance_state_clip)

    def _sanitize_reference_data(self, ref_data: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        qpos_ref, qvel_ref, ctrl_ref, contact_ref, contact_pos_ref = ref_data
        contact_ref = torch.nan_to_num(contact_ref.to(self.device, dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0)
        contact_pos_ref = torch.nan_to_num(contact_pos_ref.to(self.device, dtype=torch.float32), nan=0.0, posinf=self.guidance_state_clip, neginf=-self.guidance_state_clip)
        return (
            self._sanitize_qpos(qpos_ref),
            self._sanitize_qvel(qvel_ref),
            self._sanitize_ctrls(ctrl_ref, None),
            torch.clamp(contact_ref, 0.0, 1.0),
            torch.clamp(contact_pos_ref, -self.guidance_state_clip, self.guidance_state_clip),
        )

    def _validate_model_action_dims(self, mj_model: mujoco.MjModel) -> None:
        expected_nq = 7 + int(self.wbc_env.num_dof)
        expected_nv = 6 + int(self.wbc_env.num_dof)
        expected_nu = int(self.wbc_env.num_dof)
        if int(mj_model.nq) != expected_nq or int(mj_model.nv) != expected_nv:
            raise ValueError(f"Spider MPC prior requires nq/nv={expected_nq}/{expected_nv}, got {mj_model.nq}/{mj_model.nv}.")
        if int(mj_model.nu) != expected_nu:
            raise ValueError(f"Spider MPC prior requires nu={expected_nu}, got {mj_model.nu}.")


def _resolve_mujoco_model(wbc_env: Any) -> mujoco.MjModel | None:
    simulator = getattr(wbc_env, "simulator", None)
    if simulator is not None:
        sim = getattr(simulator, "sim", None)
        if sim is not None:
            model = getattr(sim, "mj_model", None)
            if model is not None:
                return model
        for attr in ("mj_model", "mjm"):
            model = getattr(simulator, attr, None)
            if model is not None:
                return model
    env = getattr(wbc_env, "_env", None)
    if env is not None:
        for attr in ("sim", "simulation"):
            sim = getattr(env, attr, None)
            model = getattr(sim, "mj_model", None) if sim is not None else None
            if model is not None:
                return model
    return None


def _mean_info(infos: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    if not infos:
        return out
    keys = set().union(*(info.keys() for info in infos))
    for key in keys:
        vals = []
        for info in infos:
            value = info.get(key)
            if value is None:
                continue
            arr = np.asarray(value)
            if arr.size:
                vals.append(float(np.mean(arr)))
        if vals:
            out[key] = float(np.mean(vals))
    return out


AdamSpiderMpcPrior = SpiderMpcPrior
