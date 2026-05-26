# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Simulator for sampling with MuJoCo Warp (mjwarp).

This module provides a minimal MJWP backend that matches the sampling API used by
the generic optimizer pipeline. It intentionally keeps the implementation simple
and robust (no DR groups here; see legacy script for advanced features).
"""

from __future__ import annotations

from dataclasses import dataclass
import copy

import loguru
import mujoco
import numpy as np
import torch
import warp as wp

# NOTE: this is a hacky solution to make sure domain randomization works for contact margin. Otherwise, it will create a surrogate memory for all worlds and we cannot override each individual world's contact parameters.
# mjwarp._src.io.MAX_WORLDS = 1024
from src.vendor.spider.config import Config
from src.vendor.spider.math import quat_sub
from src.vendor.spider.mujoco_utils import hide_auxiliary_geoms
from src.vendor.spider.warp_compat import ensure_mujoco_warp_compat

ensure_mujoco_warp_compat()

import mujoco_warp as mjwarp

# Initialize Warp once per process
try:
    wp.init()
except RuntimeError:
    # Already initialized
    pass


@dataclass
class MJWPEnv:
    model_cpu: mujoco.MjModel
    data_cpu: mujoco.MjData
    # Unified data sink always reflecting last step's state
    model_wp: mjwarp.Model
    data_wp: mjwarp.Data
    data_wp_prev: mjwarp.Data
    graph: wp.ScopedCapture.Graph | None
    # Device alias used for Warp allocations/launches (e.g., "cuda:1" or "cpu")
    device: str
    num_worlds: int


def _compile_step(
    model_wp: mjwarp.Model, data_wp: mjwarp.Data, device: str
) -> wp.ScopedCapture.Graph | None:
    """Warm up and capture a CUDA graph that runs a single mjwarp.step."""

    def _step_once():
        mjwarp.step(model_wp, data_wp)

    if not str(device).startswith("cuda"):
        _step_once()
        wp.synchronize()
        return None

    # Capture
    with wp.ScopedCapture() as capture:
        _step_once()
    wp.synchronize()
    return capture.graph


# TODO: define update environment parameter kernel functions, combine them compile step, also add parameter to be modified into MJWPEnv

# --
# Key functions
# --


def setup_mj_model(config: Config) -> mujoco.MjModel:
    model_cpu = mujoco.MjModel.from_xml_path(config.model_path)
    hide_auxiliary_geoms(model_cpu)
    model_cpu.opt.timestep = float(config.sim_dt)
    if config.embodiment_type in ["left", "right", "bimanual"]:
        # setup for hand
        model_cpu.opt.iterations = 20
        model_cpu.opt.ls_iterations = 50
        model_cpu.opt.o_solref = [0.02, 1.0]
        model_cpu.opt.o_solimp = [
            0.0,
            0.95,
            0.03,
            0.5,
            2,
        ]  # softer contact for sim2real
        model_cpu.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    elif config.embodiment_type in ["humanoid", "humanoid_object"]:
        # setup for humanoid
        model_cpu.opt.iterations = 5
        model_cpu.opt.ls_iterations = 10
        model_cpu.opt.o_solref = [0.02, 1.0]
        model_cpu.opt.o_solimp = [
            0.9,
            0.95,
            0.001,
            0.5,
            2,
        ]  # softer contact for sim2real
        if getattr(config, "robot_type", "") in ("adam_pro", "adam_pro_31dof"):
            # Adam Pro is noticeably more contact-sensitive than the stock humanoid
            # path, so give the solver more budget and slightly stiffer contacts.
            model_cpu.opt.iterations = 25
            model_cpu.opt.ls_iterations = 50
            model_cpu.opt.o_solref = [0.01, 1.0]
            model_cpu.opt.o_solimp = [
                0.9,
                0.97,
                0.001,
                0.5,
                2,
            ]
        model_cpu.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    return model_cpu


def setup_env(config: Config, ref_data: tuple[torch.Tensor, ...]) -> MJWPEnv:
    """Setup and reset the environment backed by MJWP.
    Returns an MJWPEnv with captured graph.
    """
    qpos_ref, qvel_ref, ctrl_ref, contact_ref, contact_pos_ref = ref_data
    qpos_init = qpos_ref[0]

    # CPU model/data
    model_cpu = setup_mj_model(config)
    data_cpu = mujoco.MjData(model_cpu)
    # Seed initial state
    arrs = (qpos_init, qvel_ref[0], ctrl_ref[0])
    data_cpu.qpos[:] = arrs[0].detach().cpu().numpy()
    data_cpu.qvel[:] = arrs[1].detach().cpu().numpy()
    data_cpu.ctrl[:] = arrs[2].detach().cpu().numpy()
    # Keep the initial state aligned with the processed reference frame.
    # Stepping here advances dynamics before optimization starts, which can
    # introduce immediate ground penetration for contact-sensitive humanoids.
    mujoco.mj_forward(model_cpu, data_cpu)

    # Move to Warp (batched worlds)
    # Set Warp default device to match config to ensure kernels/modules load on it
    wp.set_device(str(config.device))
    # Build default model/data/graph on the configured device
    dev = str(config.device)
    with wp.ScopedDevice(dev):
        default_model_wp = mjwarp.put_model(model_cpu)
        # pair_margin_override_np = (
        #     np.zeros((int(config.num_samples), model_cpu.npair)).astype(np.float32)
        #     + 0.01
        # )
        # pair_margin_override_wp = wp.from_numpy(
        #     pair_margin_override_np, dtype=wp.float32, device=dev
        # )
        # default_model_wp.pair_margin = pair_margin_override_wp

        default_data_wp = mjwarp.put_data(
            model_cpu,
            data_cpu,
            nworld=int(config.num_samples),
            nconmax=int(config.nconmax_per_env),
            njmax=int(config.njmax_per_env),
        )
        data_wp_prev = mjwarp.put_data(
            model_cpu,
            data_cpu,
            nworld=int(config.num_samples),
            nconmax=int(config.nconmax_per_env),
            njmax=int(config.njmax_per_env),
        )
        default_graph = _compile_step(default_model_wp, default_data_wp, dev)

    # Initialize env; default active is main
    return MJWPEnv(
        model_cpu=model_cpu,
        data_cpu=data_cpu,
        model_wp=default_model_wp,
        data_wp=default_data_wp,
        data_wp_prev=data_wp_prev,
        graph=default_graph,
        device=dev,
        num_worlds=int(config.num_samples),
    )


def setup_env_from_mj_model(
    config: Config,
    model: mujoco.MjModel,
    ref_data: tuple[torch.Tensor, ...],
) -> MJWPEnv:
    """Setup MJWP from an already-built MuJoCo model.

    This keeps WBC_Humanoid/MJLab's compiled robot model as the source of truth
    while reusing Spider's original MJWP batched rollout representation. The
    rollout copy is private to the optimizer and is synchronized from the
    current training state before each query.
    """
    qpos_ref, qvel_ref, ctrl_ref, _contact_ref, _contact_pos_ref = ref_data
    qpos_init = qpos_ref[0]

    model_cpu = copy.deepcopy(model)
    model_cpu.opt.timestep = float(config.sim_dt)
    data_cpu = mujoco.MjData(model_cpu)
    data_cpu.qpos[:] = qpos_init.detach().cpu().numpy()
    data_cpu.qvel[:] = qvel_ref[0].detach().cpu().numpy()
    data_cpu.ctrl[:] = ctrl_ref[0].detach().cpu().numpy()
    mujoco.mj_forward(model_cpu, data_cpu)

    wp.set_device(str(config.device))
    dev = str(config.device)
    with wp.ScopedDevice(dev):
        default_model_wp = mjwarp.put_model(model_cpu)
        default_data_wp = mjwarp.put_data(
            model_cpu,
            data_cpu,
            nworld=int(config.num_samples),
            nconmax=int(config.nconmax_per_env),
            njmax=int(config.njmax_per_env),
        )
        data_wp_prev = mjwarp.put_data(
            model_cpu,
            data_cpu,
            nworld=int(config.num_samples),
            nconmax=int(config.nconmax_per_env),
            njmax=int(config.njmax_per_env),
        )
        default_graph = _compile_step(default_model_wp, default_data_wp, dev)

    return MJWPEnv(
        model_cpu=model_cpu,
        data_cpu=data_cpu,
        model_wp=default_model_wp,
        data_wp=default_data_wp,
        data_wp_prev=data_wp_prev,
        graph=default_graph,
        device=dev,
        num_worlds=int(config.num_samples),
    )


def _weight_diff_qpos(config: Config) -> torch.Tensor:
    w = torch.ones(config.nv, device=config.device)
    if config.embodiment_type == "bimanual":
        half_dof = int(config.nu // 2)
        w[:3] = config.base_pos_rew_scale
        w[3:6] = config.base_rot_rew_scale
        w[6:half_dof] = config.joint_rew_scale
        w[half_dof : half_dof + 3] = config.base_pos_rew_scale
        w[half_dof + 3 : half_dof + 6] = config.base_rot_rew_scale
        w[half_dof + 6 : config.nu] = config.joint_rew_scale
        # object
        if config.nq_obj == 12:
            w[-12:-9] = config.pos_rew_scale
            w[-9:-6] = config.rot_rew_scale
            w[-6:-3] = config.pos_rew_scale
            w[-3:] = config.rot_rew_scale
        else:
            w[-14:-11] = config.pos_rew_scale
            w[-11:-7] = config.rot_rew_scale
            w[-7:-4] = config.pos_rew_scale
            w[-4:] = config.rot_rew_scale
    elif config.embodiment_type in ["right", "left"]:
        w[:3] = config.base_pos_rew_scale
        w[3:6] = config.base_rot_rew_scale
        w[6 : config.nu] = config.joint_rew_scale
        if config.nq_obj == 6:
            w[-6:-3] = config.pos_rew_scale
            w[-3:] = config.rot_rew_scale
        else:
            w[-7:-4] = config.pos_rew_scale
            w[-4:] = config.rot_rew_scale
    elif config.embodiment_type in ["humanoid"]:  # humanoid robot
        # robot pos and rot
        w[:3] = config.pos_rew_scale
        w[3:6] = config.rot_rew_scale
        # robot joint
        w[6:] = config.joint_rew_scale
    elif config.embodiment_type in ["humanoid_object"]:
        # robot pos and rot
        w[:3] = config.base_pos_rew_scale
        w[3:6] = config.base_rot_rew_scale
        # robot joint
        w[6:-6] = config.joint_rew_scale
        # object pos and rot
        w[-6:-3] = config.pos_rew_scale
        w[-3:] = config.rot_rew_scale
    else:
        raise ValueError(f"Invalid embodiment_type: {config.embodiment_type}")
    return w


def _diff_qpos(
    config: Config, qpos_sim: torch.Tensor, qpos_ref: torch.Tensor
) -> torch.Tensor:
    """Compute the difference between qpos_sim and qpos_ref
    TODO: replace with mujoco built-in function, not sure how to call warp internal function yet.
    """
    batch_size = qpos_sim.shape[0]
    qpos_diff = torch.zeros((batch_size, config.nv), device=config.device)
    if config.embodiment_type == "bimanual":
        if config.nq_obj == 12:
            qpos_diff[:, :-12] = qpos_sim[:, :-12] - qpos_ref[:, :-12]
            qpos_diff[:, -12:-9] = qpos_sim[:, -12:-9] - qpos_ref[:, -12:-9]
            qpos_diff[:, -9:-6] = qpos_sim[:, -9:-6] - qpos_ref[:, -9:-6]
            qpos_diff[:, -6:-3] = qpos_sim[:, -6:-3] - qpos_ref[:, -6:-3]
            qpos_diff[:, -3:] = qpos_sim[:, -3:] - qpos_ref[:, -3:]
            return qpos_diff
        # joint
        qpos_diff[:, :-12] = qpos_sim[:, :-14] - qpos_ref[:, :-14]
        # position
        qpos_diff[:, -12:-9] = qpos_sim[:, -14:-11] - qpos_ref[:, -14:-11]
        qpos_diff[:, -6:-3] = qpos_sim[:, -7:-4] - qpos_ref[:, -7:-4]
        # rotation
        qpos_diff[:, -9:-6] = quat_sub(qpos_sim[:, -11:-7], qpos_ref[:, -11:-7])
        qpos_diff[:, -3:] = quat_sub(qpos_sim[:, -4:], qpos_ref[:, -4:])
    elif config.embodiment_type in ["right", "left"]:
        if config.nq_obj == 6:
            qpos_diff[:, :-6] = qpos_sim[:, :-6] - qpos_ref[:, :-6]
            qpos_diff[:, -6:-3] = qpos_sim[:, -6:-3] - qpos_ref[:, -6:-3]
            qpos_diff[:, -3:] = qpos_sim[:, -3:] - qpos_ref[:, -3:]
            return qpos_diff
        # joint
        qpos_diff[:, :-6] = qpos_sim[:, :-7] - qpos_ref[:, :-7]
        # position
        qpos_diff[:, -6:-3] = qpos_sim[:, -7:-4] - qpos_ref[:, -7:-4]
        # rotation
        qpos_diff[:, -3:] = quat_sub(qpos_sim[:, -4:], qpos_ref[:, -4:])
    elif config.embodiment_type in ["humanoid"]:
        # joint
        qpos_diff[:, 6:] = qpos_sim[:, 7:] - qpos_ref[:, 7:]
        # position
        qpos_diff[:, :3] = qpos_sim[:, :3] - qpos_ref[:, :3]
        # rotation
        qpos_diff[:, 3:6] = quat_sub(qpos_sim[:, 3:7], qpos_ref[:, 3:7])
    elif config.embodiment_type in ["humanoid_object"]:
        qpos_humanoid = qpos_sim[:, :-7]
        qpos_object = qpos_sim[:, -7:]
        qpos_ref_humanoid = qpos_ref[:, :-7]
        qpos_ref_object = qpos_ref[:, -7:]
        # position
        qpos_diff[:, :3] = qpos_humanoid[:, :3] - qpos_ref_humanoid[:, :3]
        # rotation
        qpos_diff[:, 3:6] = quat_sub(qpos_humanoid[:, 3:7], qpos_ref_humanoid[:, 3:7])
        # joint
        qpos_diff[:, 6:-6] = qpos_humanoid[:, 7:] - qpos_ref_humanoid[:, 7:]
        # object
        qpos_diff[:, -6:-3] = qpos_object[:, :3] - qpos_ref_object[:, :3]
        qpos_diff[:, -3:] = quat_sub(qpos_object[:, 3:7], qpos_ref_object[:, 3:7])
    else:
        raise ValueError(f"Invalid embodiment_type: {config.embodiment_type}")
    return qpos_diff


def _get_body_mass_tensors(
    config: Config, env: MJWPEnv
) -> tuple[torch.Tensor, torch.Tensor]:
    if not hasattr(env, "_body_mass_torch"):
        body_mass = torch.as_tensor(
            env.model_cpu.body_mass,
            device=config.device,
            dtype=torch.float32,
        )
        env._body_mass_torch = body_mass
        env._total_body_mass_torch = torch.clamp(body_mass.sum(), min=1e-6)
    return env._body_mass_torch, env._total_body_mass_torch


def _compute_world_com(config: Config, env: MJWPEnv) -> torch.Tensor:
    body_mass, total_mass = _get_body_mass_tensors(config, env)
    xipos = wp.to_torch(env.data_wp.xipos)
    return (xipos * body_mass.view(1, -1, 1)).sum(dim=1) / total_mass


def _extract_yaw_from_xmat_flat(xmat_flat: torch.Tensor) -> torch.Tensor:
    """Extract yaw from either a flattened (..., 9) or matrix (..., 3, 3) xmat."""
    if xmat_flat.shape[-2:] == (3, 3):
        return torch.atan2(xmat_flat[..., 1, 0], xmat_flat[..., 0, 0])
    if xmat_flat.shape[-1] == 9:
        return torch.atan2(xmat_flat[..., 3], xmat_flat[..., 0])
    raise ValueError(
        f"Unsupported xmat shape for yaw extraction: {tuple(xmat_flat.shape)}"
    )


def _world_to_yaw_local(vec: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    out = vec.clone()
    out[..., 0] = c * vec[..., 0] + s * vec[..., 1]
    out[..., 1] = -s * vec[..., 0] + c * vec[..., 1]
    return out


def _get_contact_anchor_tensors(
    config: Config,
    env: MJWPEnv,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    contact_site_ids = getattr(config, "contact_site_ids", [])
    if len(contact_site_ids) > 0:
        site_ids = torch.as_tensor(
            contact_site_ids,
            device=config.device,
            dtype=torch.long,
        )
        site_xpos = wp.to_torch(env.data_wp.site_xpos)
        site_xmat = wp.to_torch(env.data_wp.site_xmat)
        return site_xpos[:, site_ids, :], site_xmat[:, site_ids, :]

    contact_body_ids = getattr(config, "contact_body_ids", [])
    if len(contact_body_ids) > 0:
        body_ids = torch.as_tensor(
            contact_body_ids,
            device=config.device,
            dtype=torch.long,
        )
        body_xpos = wp.to_torch(env.data_wp.xpos)
        body_xmat = wp.to_torch(env.data_wp.xmat)
        return body_xpos[:, body_ids, :], body_xmat[:, body_ids, :]

    return None, None


def _compute_support_local_com_tracking(
    config: Config,
    env: MJWPEnv,
    contact_ref: torch.Tensor,
    com_pos_ref_local: torch.Tensor | None,
    com_vel_ref_local: torch.Tensor | None,
    com_angmom_ref_local: torch.Tensor | None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Track support-relative CoM position, velocity, and angular momentum proxy.

    The support frame is yaw-aligned with the active support contact(s). When the
    reference has no active support contact (e.g. flight phase), these terms are
    disabled so they do not suppress jump-like motions.
    """
    zero = torch.zeros(env.num_worlds, device=config.device)
    anchor_pos, anchor_xmat = _get_contact_anchor_tensors(config, env)
    if anchor_pos is None or anchor_xmat is None:
        env._reward_cache = None
        return zero, zero, zero, zero, zero, zero

    num_contacts = min(anchor_pos.shape[1], contact_ref.shape[0])
    if num_contacts == 0:
        env._reward_cache = None
        return zero, zero, zero, zero, zero, zero

    active_mask = contact_ref[:num_contacts] > 0.5
    if not torch.any(active_mask):
        env._reward_cache = None
        return zero, zero, zero, zero, zero, zero

    current_support = anchor_pos[:, :num_contacts, :][:, active_mask, :].mean(dim=1)
    current_support_yaw = torch.atan2(
        torch.sin(
            _extract_yaw_from_xmat_flat(anchor_xmat[:, :num_contacts, :][:, active_mask, :])
        ).mean(
            dim=1
        ),
        torch.cos(
            _extract_yaw_from_xmat_flat(anchor_xmat[:, :num_contacts, :][:, active_mask, :])
        ).mean(
            dim=1
        ),
    )

    com_world = _compute_world_com(config, env)
    com_rel_local = _world_to_yaw_local(
        com_world - current_support, current_support_yaw
    )

    cache = getattr(env, "_reward_cache", None)
    if (
        cache is None
        or "com_rel_local" not in cache
        or cache["com_rel_local"].shape != com_rel_local.shape
    ):
        com_vel_local = torch.zeros_like(com_rel_local)
    else:
        com_vel_local = (com_rel_local - cache["com_rel_local"]) / config.sim_dt
    env._reward_cache = {"com_rel_local": com_rel_local.detach().clone()}

    com_angmom_local = torch.cross(com_rel_local, com_vel_local, dim=1)

    if com_pos_ref_local is None:
        pos_target = torch.zeros_like(com_rel_local)
    else:
        pos_target = com_pos_ref_local.unsqueeze(0)
    if com_vel_ref_local is None:
        vel_target = torch.zeros_like(com_vel_local)
    else:
        vel_target = com_vel_ref_local.unsqueeze(0)
    if com_angmom_ref_local is None:
        angmom_target = torch.zeros_like(com_angmom_local)
    else:
        angmom_target = com_angmom_ref_local.unsqueeze(0)

    com_xy_dist = torch.norm(com_rel_local[:, :2] - pos_target[:, :2], p=2, dim=1)
    com_vel_xy_dist = torch.norm(com_vel_local[:, :2] - vel_target[:, :2], p=2, dim=1)
    com_angmom_xy_dist = torch.norm(
        com_angmom_local[:, :2] - angmom_target[:, :2], p=2, dim=1
    )

    com_rew = -config.com_tracking_rew_scale * com_xy_dist
    com_vel_rew = -config.com_vel_tracking_rew_scale * com_vel_xy_dist
    com_angmom_rew = -config.com_angmom_tracking_rew_scale * com_angmom_xy_dist
    return (
        com_rew,
        com_xy_dist,
        com_vel_rew,
        com_vel_xy_dist,
        com_angmom_rew,
        com_angmom_xy_dist,
    )


def _compute_support_foot_flatness_tracking(
    config: Config,
    env: MJWPEnv,
    contact_ref: torch.Tensor,
    foot_flat_ref: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Track support-foot heel/toe height difference with a light support-phase penalty."""
    zero = torch.zeros(env.num_worlds, device=config.device)
    foot_flat_site_ids = getattr(config, "foot_flat_site_ids", [])
    if len(foot_flat_site_ids) < 4:
        return zero, zero

    num_feet = min(contact_ref.shape[0], len(foot_flat_site_ids) // 2)
    if num_feet == 0:
        return zero, zero

    active_mask = (contact_ref[:num_feet] > 0.5).to(dtype=torch.float32)
    if not torch.any(active_mask):
        return zero, zero

    site_xpos = wp.to_torch(env.data_wp.site_xpos)
    probe_site_ids = torch.as_tensor(
        foot_flat_site_ids[: num_feet * 2],
        device=config.device,
        dtype=torch.long,
    )
    probe_pos = site_xpos[:, probe_site_ids, :].view(env.num_worlds, num_feet, 2, 3)
    flat_delta = probe_pos[:, :, 1, 2] - probe_pos[:, :, 0, 2]

    if foot_flat_ref is None:
        flat_target = torch.zeros_like(flat_delta)
    else:
        flat_target = foot_flat_ref[:num_feet].unsqueeze(0)

    flat_error = torch.abs(flat_delta - flat_target) * active_mask.unsqueeze(0)
    active_count = torch.clamp(active_mask.sum(), min=1.0)
    foot_flat_dist = flat_error.sum(dim=1) / active_count
    foot_flat_rew = -config.foot_flat_rew_scale * foot_flat_dist
    return foot_flat_rew, foot_flat_dist


def get_reward(
    config: Config,
    env: MJWPEnv,
    ref: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Non-terminal step reward for MJWP batched worlds.
    ref is a tuple: (qpos_ref, qvel_ref, ctrl_ref, contact_ref, contact_pos_ref)
    Returns (N,)

    TODO: move reward computation to task-specific module
    """
    qpos_ref, qvel_ref, ctrl_ref, contact_ref, contact_pos_ref = ref[:5]
    extra_ref_idx = 5
    com_pos_ref_local = None
    com_vel_ref_local = None
    com_angmom_ref_local = None
    if (
        config.com_tracking_rew_scale > 0.0
        or config.com_vel_tracking_rew_scale > 0.0
        or config.com_angmom_tracking_rew_scale > 0.0
    ):
        if len(ref) > extra_ref_idx:
            com_pos_ref_local = ref[extra_ref_idx]
        if len(ref) > extra_ref_idx + 1:
            com_vel_ref_local = ref[extra_ref_idx + 1]
        if len(ref) > extra_ref_idx + 2:
            com_angmom_ref_local = ref[extra_ref_idx + 2]
        extra_ref_idx += 3
    foot_flat_ref = ref[extra_ref_idx] if len(ref) > extra_ref_idx else None
    qpos_sim = wp.to_torch(env.data_wp.qpos)
    qvel_sim = wp.to_torch(env.data_wp.qvel)

    # weighted qpos tracking
    qpos_diff = _diff_qpos(
        config, qpos_sim, qpos_ref.unsqueeze(0).repeat(qpos_sim.shape[0], 1)
    )
    qpos_weight = _weight_diff_qpos(config)
    delta_qpos = qpos_diff * qpos_weight
    qpos_dist = torch.norm(delta_qpos, p=2, dim=1)
    qvel_dist = torch.norm(qvel_sim - qvel_ref, p=2, dim=1)

    qpos_rew = -qpos_dist * 1.0
    qvel_rew = -config.vel_rew_scale * qvel_dist * 1.0

    # contact reward
    anchor_pos, _anchor_xmat = _get_contact_anchor_tensors(config, env)
    if config.contact_rew_scale > 0.0 and anchor_pos is not None:
        num_contacts = min(anchor_pos.shape[1], contact_pos_ref.shape[0], contact_ref.shape[0])
        contact_pos = anchor_pos[:, :num_contacts, :]
        contact_pos_target = contact_pos_ref[:num_contacts].unsqueeze(0)
        contact_dist = torch.norm(contact_pos - contact_pos_target, p=2, dim=-1)
        contact_dist_masked = contact_dist * contact_ref[:num_contacts].unsqueeze(0)
        contact_rew = -config.contact_rew_scale * contact_dist_masked.sum(dim=1)
    else:
        contact_rew = torch.zeros_like(qpos_rew)

    if (
        config.com_tracking_rew_scale > 0.0
        or config.com_vel_tracking_rew_scale > 0.0
        or config.com_angmom_tracking_rew_scale > 0.0
    ):
        (
            com_rew,
            com_xy_dist,
            com_vel_rew,
            com_vel_xy_dist,
            com_angmom_rew,
            com_angmom_xy_dist,
        ) = _compute_support_local_com_tracking(
            config,
            env,
            contact_ref,
            com_pos_ref_local,
            com_vel_ref_local,
            com_angmom_ref_local,
        )
    else:
        com_rew = torch.zeros_like(qpos_rew)
        com_xy_dist = torch.zeros_like(qpos_rew)
        com_vel_rew = torch.zeros_like(qpos_rew)
        com_vel_xy_dist = torch.zeros_like(qpos_rew)
        com_angmom_rew = torch.zeros_like(qpos_rew)
        com_angmom_xy_dist = torch.zeros_like(qpos_rew)

    if config.foot_flat_rew_scale > 0.0:
        foot_flat_rew, foot_flat_dist = _compute_support_foot_flatness_tracking(
            config,
            env,
            contact_ref,
            foot_flat_ref,
        )
    else:
        foot_flat_rew = torch.zeros_like(qpos_rew)
        foot_flat_dist = torch.zeros_like(qpos_rew)

    reward = (
        qpos_rew
        + qvel_rew
        + contact_rew
        + com_rew
        + com_vel_rew
        + com_angmom_rew
        + foot_flat_rew
    )

    info = {
        "qpos_dist": qpos_dist,
        "qvel_dist": qvel_dist,
        "contact_rew": contact_rew,
        "com_rew": com_rew,
        "com_xy_dist": com_xy_dist,
        "com_vel_rew": com_vel_rew,
        "com_vel_xy_dist": com_vel_xy_dist,
        "com_angmom_rew": com_angmom_rew,
        "com_angmom_xy_dist": com_angmom_xy_dist,
        "foot_flat_rew": foot_flat_rew,
        "foot_flat_dist": foot_flat_dist,
        "qpos_rew": qpos_rew,
        "qvel_rew": qvel_rew,
    }
    return reward, info


def get_terminal_reward(
    config: Config,
    env: MJWPEnv,
    ref_slice: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Terminal reward focusing on object tracking."""
    # return config.terminal_rew_scale * get_reward(config, env, ref_slice)
    # qpos_ref, qvel_ref, ctrl_ref, contact_ref, _ = ref_slice
    # qpos_sim = wp.to_torch(env.data_wp.qpos)
    # qpos_weight = torch.zeros(qpos_sim.shape[1], device=config.device)
    # if config.embodiment_type == "bimanual":
    #     qpos_weight[-14:-11] = config.pos_rew_scale
    #     qpos_weight[-11:-7] = config.rot_rew_scale
    #     qpos_weight[-7:-4] = config.pos_rew_scale
    #     qpos_weight[-4:] = config.rot_rew_scale
    # elif config.embodiment_type in ["right", "left"]:
    #     qpos_weight[-7:-4] = config.pos_rew_scale
    #     qpos_weight[-4:] = config.rot_rew_scale
    # elif config.embodiment_type in ["CMU", "DanceDB"]:
    #     qpos_weight[:3] = config.pos_rew_scale
    #     qpos_weight[3:7] = config.rot_rew_scale
    # else:
    #     raise ValueError(f"Invalid embodiment_type: {config.embodiment_type}")
    # delta_qpos = (qpos_sim - qpos_ref) * qpos_weight
    # cost_object = config.terminal_rew_scale * torch.sum(delta_qpos**2, dim=1)

    rew, info = get_reward(config, env, ref_slice)
    terminal_rew = config.terminal_rew_scale * rew
    return terminal_rew, info


def get_terminate(
    config: Config, env: MJWPEnv, ref_slice: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    # compute object position and orientation error, compare to thereshold
    qpos_sim = wp.to_torch(env.data_wp.qpos)
    qpos_ref, qvel_ref, ctrl_ref, contact_ref, _contact_pos_ref = ref_slice[:5]
    if config.embodiment_type == "bimanual":
        if config.nq_obj == 12:
            right_obj_pos = qpos_sim[:, -12:-9]
            right_obj_pos_ref = qpos_ref[-12:-9].unsqueeze(0)
            right_obj_pos_error = torch.norm(
                right_obj_pos - right_obj_pos_ref, p=2, dim=1
            )
            right_obj_rot = qpos_sim[:, -9:-6]
            right_obj_rot_ref = qpos_ref[-9:-6].unsqueeze(0)
            right_obj_rot_error = torch.norm(
                right_obj_rot - right_obj_rot_ref, p=2, dim=1
            )
            left_obj_pos = qpos_sim[:, -6:-3]
            left_obj_pos_ref = qpos_ref[-6:-3].unsqueeze(0)
            left_obj_pos_error = torch.norm(left_obj_pos - left_obj_pos_ref, p=2, dim=1)
            left_obj_rot = qpos_sim[:, -3:]
            left_obj_rot_ref = qpos_ref[-3:].unsqueeze(0)
            left_obj_rot_error = torch.norm(left_obj_rot - left_obj_rot_ref, p=2, dim=1)
            if torch.all(right_obj_pos_ref.abs() < 1e-4):
                right_obj_pos_error *= 0.0
                right_obj_rot_error *= 0.0
            if torch.all(left_obj_pos_ref.abs() < 1e-4):
                left_obj_pos_error *= 0.0
                left_obj_rot_error *= 0.0
            terminate = (
                (left_obj_pos_error > config.object_pos_threshold)
                | (right_obj_pos_error > config.object_pos_threshold)
                | (left_obj_rot_error > config.object_rot_threshold)
                | (right_obj_rot_error > config.object_rot_threshold)
            )
            return terminate
        left_obj_pos = qpos_sim[:, -14:-11]
        left_obj_pos_ref = qpos_ref[-14:-11].unsqueeze(0)
        left_obj_pos_error = torch.norm(left_obj_pos - left_obj_pos_ref, p=2, dim=1)
        left_obj_quat = qpos_sim[:, -11:-7]
        left_obj_quat_ref = qpos_ref[-11:-7].unsqueeze(0)
        left_obj_quat_error = torch.norm(
            quat_sub(left_obj_quat, left_obj_quat_ref.repeat(qpos_sim.shape[0], 1)),
            p=2,
            dim=1,
        )
        right_obj_pos = qpos_sim[:, -7:-4]
        right_obj_pos_ref = qpos_ref[-7:-4].unsqueeze(0)
        right_obj_pos_error = torch.norm(right_obj_pos - right_obj_pos_ref, p=2, dim=1)
        right_obj_quat = qpos_sim[:, -4:]
        right_obj_quat_ref = qpos_ref[-4:].unsqueeze(0)
        right_obj_quat_error = torch.norm(
            quat_sub(right_obj_quat, right_obj_quat_ref.repeat(qpos_sim.shape[0], 1)),
            p=2,
            dim=1,
        )
        # special case: only have left object
        if torch.all(right_obj_pos_ref.abs() < 1e-4):
            right_obj_pos_error *= 0.0
            right_obj_quat_error *= 0.0
        # special case: only have right object
        if torch.all(left_obj_pos_ref.abs() < 1e-4):
            left_obj_pos_error *= 0.0
            left_obj_quat_error *= 0.0
        terminate = (
            (left_obj_pos_error > config.object_pos_threshold)
            | (right_obj_pos_error > config.object_pos_threshold)
            | (left_obj_quat_error > config.object_rot_threshold)
            | (right_obj_quat_error > config.object_rot_threshold)
        )
    elif config.embodiment_type in ["right", "left"]:
        if config.nq_obj == 6:
            obj_pos = qpos_sim[:, -6:-3]
            obj_pos_ref = qpos_ref[-6:-3].unsqueeze(0)
            obj_pos_error = torch.norm(obj_pos - obj_pos_ref, p=2, dim=1)
            obj_rot = qpos_sim[:, -3:]
            obj_rot_ref = qpos_ref[-3:].unsqueeze(0)
            obj_rot_error = torch.norm(obj_rot - obj_rot_ref, p=2, dim=1)
            terminate = (obj_pos_error > config.object_pos_threshold) | (
                obj_rot_error > config.object_rot_threshold
            )
            return terminate
        obj_pos = qpos_sim[:, -7:-4]
        obj_pos_ref = qpos_ref[-7:-4].unsqueeze(0)
        obj_pos_error = torch.norm(obj_pos - obj_pos_ref, p=2, dim=1)
        obj_quat = qpos_sim[:, -4:]
        obj_quat_ref = qpos_ref[-4:].unsqueeze(0)
        obj_quat_error = torch.norm(
            quat_sub(obj_quat, obj_quat_ref.repeat(qpos_sim.shape[0], 1)), p=2, dim=1
        )
        terminate = (obj_pos_error > config.object_pos_threshold) | (
            obj_quat_error > config.object_rot_threshold
        )
    elif config.embodiment_type in ["humanoid", "humanoid_object"]:
        base_pos = qpos_sim[:, :3]
        base_pos_ref = qpos_ref[:3].unsqueeze(0)
        base_pos_error = torch.norm(base_pos - base_pos_ref, p=2, dim=1)
        base_quat = qpos_sim[:, 3:7]
        base_quat_ref = qpos_ref[3:7].unsqueeze(0)
        base_quat_error = torch.norm(
            quat_sub(base_quat, base_quat_ref.repeat(qpos_sim.shape[0], 1)), p=2, dim=1
        )
        terminate = (base_pos_error > config.base_pos_threshold) | (
            base_quat_error > config.base_rot_threshold
        )
    else:
        raise ValueError(f"Invalid embodiment_type: {config.embodiment_type}")
    return terminate


def get_qpos(config: Config, env: MJWPEnv) -> torch.Tensor:
    return wp.to_torch(env.data_wp.qpos)


def set_qpos(config: Config, env: MJWPEnv, qpos: torch.Tensor):
    qpos = qpos.to(config.device)
    if qpos.dim() == 1:
        qpos = qpos.unsqueeze(0).repeat(env.num_worlds, 1)
    wp.copy(env.data_wp.qpos, wp.from_torch(qpos))
    # reset velocities/time as well for consistency
    zero_qvel = torch.zeros((env.num_worlds, env.model_cpu.nv), device=config.device)
    wp.copy(env.data_wp.qvel, wp.from_torch(zero_qvel))
    wp.copy(
        env.data_wp.time,
        wp.from_torch(
            torch.zeros(env.num_worlds, dtype=torch.float32, device=config.device)
        ),
    )


def get_qvel(config: Config, env: MJWPEnv) -> torch.Tensor:
    return wp.to_torch(env.data_wp.qvel)


def compute_contact_point_delta(
    contact_mask_step: torch.Tensor,
    contact_pos_ref_step: torch.Tensor,
    site_xpos: torch.Tensor,
    hand_contact_site_ids: list[int | None],
    contact_indices: list[int],
) -> torch.Tensor | None:
    """Compute mean contact position delta for a hand (current - reference).

    Args:
        contact_mask_step: (N_contact,) mask for active contacts.
        contact_pos_ref_step: (N_contact, 3) reference contact positions.
        site_xpos: (N_site, 3) current site positions for the active world.
        hand_contact_site_ids: list mapping contact indices to site ids (None if missing).
        contact_indices: indices for the hand contacts to aggregate.
    """
    current_positions = []
    reference_positions = []
    for idx in contact_indices:
        if idx >= len(hand_contact_site_ids) or idx >= contact_pos_ref_step.shape[0]:
            continue
        sid = hand_contact_site_ids[idx]
        if sid is None or contact_mask_step[idx] <= 0.5:
            continue
        current_positions.append(site_xpos[sid])
        reference_positions.append(contact_pos_ref_step[idx])

    if not current_positions:
        return None

    current_mean = torch.stack(current_positions, dim=0).mean(dim=0)
    reference_mean = torch.stack(reference_positions, dim=0).mean(dim=0)
    return current_mean - reference_mean


def get_trace(config: Config, env: MJWPEnv) -> torch.Tensor:
    """Return per-world trace points used for visualization. Minimal default returns
    an empty trace set of shape (N, 0, 3) when not configured.
    """
    if len(getattr(config, "trace_site_ids", [])) == 0:
        return torch.empty((env.num_worlds, 0, 3), device=config.device)
    site_xpos = wp.to_torch(env.data_wp.site_xpos)  # (N, nsite, 3)
    return site_xpos[:, config.trace_site_ids, :]


def save_state(env: MJWPEnv):
    """Clone the essential set of Warp arrays to restore later.
    Includes core state variables and key derived quantities.
    """
    _copy_state(env.data_wp, env.data_wp_prev)
    env._saved_reward_cache = None
    if getattr(env, "_reward_cache", None) is not None:
        env._saved_reward_cache = {
            key: value.clone() for key, value in env._reward_cache.items()
        }
    return env
    # qpos = wp.clone(env.data_wp.qpos)
    # qvel = wp.clone(env.data_wp.qvel)
    # qacc = wp.clone(env.data_wp.qacc)
    # time_arr = wp.clone(env.data_wp.time)
    # ctrl = wp.clone(env.data_wp.ctrl) if hasattr(env.data_wp, "ctrl") else None
    # act = wp.clone(env.data_wp.act) if hasattr(env.data_wp, "act") else None
    # act_dot = wp.clone(env.data_wp.act_dot) if hasattr(env.data_wp, "act_dot") else None
    # site_xpos = wp.clone(env.data_wp.site_xpos)
    # site_xmat = wp.clone(env.data_wp.site_xmat)
    # mocap_pos = (
    #     wp.clone(env.data_wp.mocap_pos) if hasattr(env.data_wp, "mocap_pos") else None
    # )
    # mocap_quat = (
    #     wp.clone(env.data_wp.mocap_quat) if hasattr(env.data_wp, "mocap_quat") else None
    # )
    # energy = wp.clone(env.data_wp.energy) if hasattr(env.data_wp, "energy") else None
    # return (
    #     qpos,
    #     qvel,
    #     qacc,
    #     time_arr,
    #     ctrl,
    #     act,
    #     act_dot,
    #     site_xpos,
    #     site_xmat,
    #     mocap_pos,
    #     mocap_quat,
    #     energy,
    # )


def load_state(env: MJWPEnv, state):
    _copy_state(env.data_wp_prev, env.data_wp)
    saved_reward_cache = getattr(env, "_saved_reward_cache", None)
    if saved_reward_cache is None:
        env._reward_cache = None
    else:
        env._reward_cache = {
            key: value.clone() for key, value in saved_reward_cache.items()
        }
    return env
    # (
    #     qpos,
    #     qvel,
    #     qacc,
    #     time_arr,
    #     ctrl,
    #     act,
    #     act_dot,
    #     site_xpos,
    #     site_xmat,
    #     mocap_pos,
    #     mocap_quat,
    #     energy,
    # ) = state
    # wp.copy(env.data_wp.qpos, qpos)
    # wp.copy(env.data_wp.qvel, qvel)
    # wp.copy(env.data_wp.qacc, qacc)
    # wp.copy(env.data_wp.time, time_arr)
    # if ctrl is not None and hasattr(env.data_wp, "ctrl"):
    #     wp.copy(env.data_wp.ctrl, ctrl)
    # if act is not None and hasattr(env.data_wp, "act"):
    #     wp.copy(env.data_wp.act, act)
    # if act_dot is not None and hasattr(env.data_wp, "act_dot"):
    #     wp.copy(env.data_wp.act_dot, act_dot)
    # if mocap_pos is not None and hasattr(env.data_wp, "mocap_pos"):
    #     wp.copy(env.data_wp.mocap_pos, mocap_pos)
    # if mocap_quat is not None and hasattr(env.data_wp, "mocap_quat"):
    #     wp.copy(env.data_wp.mocap_quat, mocap_quat)
    # if energy is not None and hasattr(env.data_wp, "energy"):
    #     wp.copy(env.data_wp.energy, energy)
    # if site_xpos is not None and hasattr(env.data_wp, "site_xpos"):
    #     wp.copy(env.data_wp.site_xpos, site_xpos)
    # if site_xmat is not None and hasattr(env.data_wp, "site_xmat"):
    #     wp.copy(env.data_wp.site_xmat, site_xmat)
    # return env


def apply_perturbation(config: Config, env: MJWPEnv):
    perturb_force = float(getattr(config, "perturb_force", 0.0))
    perturb_torque = float(getattr(config, "perturb_torque", 0.0))
    if perturb_force == 0.0 and perturb_torque == 0.0:
        return env

    # get object id
    body_ids = getattr(env, "_perturb_body_ids", None)
    if body_ids is None:
        body_ids = (
            mujoco.mj_name2id(env.model_cpu, mujoco.mjtObj.mjOBJ_BODY, "right_object"),
            mujoco.mj_name2id(env.model_cpu, mujoco.mjtObj.mjOBJ_BODY, "left_object"),
        )
        env._perturb_body_ids = body_ids
    right_obj_id, left_obj_id = body_ids
    if right_obj_id == -1 and left_obj_id == -1:
        return env

    xfrc_applied = wp.to_torch(env.data_wp.xfrc_applied)
    if right_obj_id != -1:
        xfrc_applied[:, right_obj_id, :3] = perturb_force
        xfrc_applied[:, right_obj_id, 3:] = perturb_torque
    if left_obj_id != -1:
        xfrc_applied[:, left_obj_id, :3] = perturb_force
        xfrc_applied[:, left_obj_id, 3:] = perturb_torque
    wp.copy(env.data_wp.xfrc_applied, wp.from_torch(xfrc_applied))
    return env


def step_env(config: Config, env: MJWPEnv, ctrl_mujoco: torch.Tensor):
    """Step all worlds with provided MuJoCo-format controls of shape (N, nu)."""
    if ctrl_mujoco.dim() == 1:
        ctrl_mujoco = ctrl_mujoco.unsqueeze(0).repeat(env.num_worlds, 1)
    # Ensure we operate on the correct CUDA context/device
    with wp.ScopedDevice(env.device):
        # apply perturbation
        env = apply_perturbation(config, env)
        # step control
        wp.copy(env.data_wp.ctrl, wp.from_torch(ctrl_mujoco.to(torch.float32)))
        if env.graph is None:
            mjwarp.step(env.model_wp, env.data_wp)
            wp.synchronize()
        else:
            wp.capture_launch(env.graph)


def save_env_params(config: Config, env: MJWPEnv):
    """Save the current simulation parameters."""
    # Only record which group is active; parameters are embedded in separate models
    # TODO: explicitly read pair_margin and xy_offset from env.data_wp
    # currently we choose this solution since pair_margin has a huge virtual dimension,
    # convert it to torch would lead to OOM
    pair_margin = 0.0
    xy_offset = 0.0
    return {"pair_margin": pair_margin, "xy_offset": xy_offset}


def load_env_params(config: Config, env: MJWPEnv, env_param: dict):
    """Load the simulation parameters.

    Parameters to be updated:
    - pair_margin
    - xy_offset of the object
    """
    # update model parameters (pair_margin)
    if "pair_margin" in env_param:
        pair_margin_single_np = np.full(
            shape=(config.npair,), fill_value=env_param["pair_margin"], dtype=np.float32
        )

        # 2. Copy this small array to the GPU
        pair_margin_override_wp = wp.from_numpy(
            pair_margin_single_np, dtype=wp.float32, device=config.device
        )

        # 3. Apply the stride trick to broadcast it
        # This makes Warp treat the single instance as if it were num_samples copies
        # without allocating any new memory.
        pair_margin_override_wp.strides = (0,) + pair_margin_override_wp.strides
        pair_margin_override_wp.shape = (
            config.num_samples,
        ) + pair_margin_override_wp.shape
        pair_margin_override_wp.ndim += 1
        wp.copy(env.model_wp.pair_margin, pair_margin_override_wp)

    # update object position (NOTE: currently, xy_offset is only one scalar, which means we only update in the diagonal direction)
    if "xy_offset" in env_param:
        qpos_override_th = wp.to_torch(env.data_wp.qpos)
        # TODO: make object pos detection automatic
        if config.embodiment_type == "bimanual":
            qpos_override_th[:, -14:-12] = (
                qpos_override_th[:, -14:-12] + env_param["xy_offset"]
            )
            qpos_override_th[:, -12:-10] = (
                qpos_override_th[:, -12:-10] + env_param["xy_offset"]
            )
        elif config.embodiment_type in ["right", "left"]:
            qpos_override_th[:, -7:-5] = (
                qpos_override_th[:, -7:-5] + env_param["xy_offset"]
            )

        wp.copy(env.data_wp.qpos, wp.from_torch(qpos_override_th))

    # update object actuator gains
    if "kp" in env_param or "kd" in env_param:
        actuator_ids = config.object_actuator_ids
        if not actuator_ids:
            loguru.logger.warning(
                "Object actuator ids are empty; skipping kp/kd updates."
            )
        else:
            kp = env_param.get("kp")
            kd = env_param.get("kd")
            if kp is None or kd is None:
                loguru.logger.warning(
                    "Both kp and kd are required to update actuator gains; skipping."
                )
            else:
                kp_np = np.asarray(kp, dtype=np.float32)
                kd_np = np.asarray(kd, dtype=np.float32)
                if kp_np.ndim == 0:
                    kp_np = np.full((len(actuator_ids),), kp_np, dtype=np.float32)
                if kd_np.ndim == 0:
                    kd_np = np.full((len(actuator_ids),), kd_np, dtype=np.float32)
                if kp_np.shape[0] != len(actuator_ids) or kd_np.shape[0] != len(
                    actuator_ids
                ):
                    raise ValueError(
                        "kp/kd size mismatch for object actuators: "
                        f"kp={kp_np.shape}, kd={kd_np.shape}, "
                        f"expected={len(actuator_ids)}"
                    )

                # Update CPU model (used for viewer and as source of truth)
                env.model_cpu.actuator_gainprm[actuator_ids, 0] = kp_np
                env.model_cpu.actuator_biasprm[actuator_ids, 1] = -kd_np

                # Propagate to MJWarp model if available
                if hasattr(env.model_wp, "actuator_gainprm") and hasattr(
                    env.model_wp, "actuator_biasprm"
                ):
                    gain_full = np.array(
                        env.model_cpu.actuator_gainprm, dtype=np.float32
                    )
                    bias_full = np.array(
                        env.model_cpu.actuator_biasprm, dtype=np.float32
                    )
                    wp.copy(
                        env.model_wp.actuator_gainprm,
                        wp.from_numpy(
                            gain_full, dtype=wp.float32, device=config.device
                        ),
                    )
                    wp.copy(
                        env.model_wp.actuator_biasprm,
                        wp.from_numpy(
                            bias_full, dtype=wp.float32, device=config.device
                        ),
                    )
                else:
                    loguru.logger.warning(
                        "MJWarp model has no actuator_gainprm/biasprm; updated CPU model only."
                    )

    return env


def _broadcast_state(data_wp, num_worlds: int):
    """Broadcast state from first world/env to all worlds/envs.

    This is a generic function that can be used by both MJWP and HDMI simulators.

    Args:
        data_wp: MuJoCo Warp data object (mjwarp.Data or wrapped version)
        num_worlds: Number of parallel worlds/environments
    """
    # Core state variables - always try these first
    qpos0 = wp.to_torch(data_wp.qpos)[:1]
    qvel0 = wp.to_torch(data_wp.qvel)[:1]
    time0 = wp.to_torch(data_wp.time)[:1]
    ctrl0 = wp.to_torch(data_wp.ctrl)[:1]

    # Handle time specially as it might be 1D
    if time0.dim() == 1:
        time_repeated = time0.repeat(num_worlds)
    else:
        time_repeated = time0.repeat(num_worlds, 1)

    wp.copy(data_wp.qpos, wp.from_torch(qpos0.repeat(num_worlds, 1)))
    wp.copy(data_wp.qvel, wp.from_torch(qvel0.repeat(num_worlds, 1)))
    wp.copy(data_wp.time, wp.from_torch(time_repeated))
    wp.copy(data_wp.ctrl, wp.from_torch(ctrl0.repeat(num_worlds, 1)))

    def _try_repeat_copy(field) -> None:
        try:
            value0 = wp.to_torch(field)[:1]
            if value0.numel() == 0:
                return
            repeats = [num_worlds] + [1] * max(value0.dim() - 1, 0)
            repeated = value0.repeat(*repeats)
            wp.copy(field, wp.from_torch(repeated))
        except Exception:
            return

    # Additional state fields can vary across MJWarp backends/platforms.
    for field in [
        data_wp.qacc,
        data_wp.act,
        data_wp.act_dot,
        data_wp.qfrc_applied,
        data_wp.xfrc_applied,
        data_wp.mocap_pos,
        data_wp.mocap_quat,
        data_wp.xpos,
        data_wp.xquat,
        data_wp.xmat,
        data_wp.geom_xpos,
        data_wp.geom_xmat,
        data_wp.site_xpos,
    ]:
        _try_repeat_copy(field)


def sync_env(config: Config, env: MJWPEnv, mj_data: mujoco.MjData):
    """Broadcast the state from first env to all envs

    This function synchronizes states from the first environment to all environments.
    Uses safe copying with buffer size validation to avoid mismatches.
    """
    _broadcast_state(env.data_wp, env.num_worlds)


def sync_env_mujoco(config: Config, env: MJWPEnv, mj_data: mujoco.MjData):
    """Sync state from mj_data to env.data_wp"""
    # Define field mappings with their data and target shapes
    fields = [
        # Core state variables
        ("qpos", mj_data.qpos, (env.data_wp.nworld, -1)),
        ("qvel", mj_data.qvel, (env.data_wp.nworld, -1)),
        ("qacc", mj_data.qacc, (env.data_wp.nworld, -1)),
        ("time", np.array([mj_data.time], dtype=np.float32), (env.data_wp.nworld, 1)),
        ("ctrl", mj_data.ctrl, (env.data_wp.nworld, -1)),
        ("act", mj_data.act, (env.data_wp.nworld, -1)),
        ("act_dot", mj_data.act_dot, (env.data_wp.nworld, -1)),
        ("qacc_warmstart", mj_data.qacc_warmstart, (env.data_wp.nworld, -1)),
        # Forces
        ("qfrc_applied", mj_data.qfrc_applied, (env.data_wp.nworld, -1)),
        ("xfrc_applied", mj_data.xfrc_applied, (env.data_wp.nworld, -1, -1)),
        # Energy (2D: kinetic + potential)
        ("energy", mj_data.energy, (env.data_wp.nworld, 2)),
        # Mocap data
        ("mocap_pos", mj_data.mocap_pos, (env.data_wp.nworld, -1, 3)),
        ("mocap_quat", mj_data.mocap_quat, (env.data_wp.nworld, -1, 4)),
        # Spatial transformations
        ("xpos", mj_data.xpos, (env.data_wp.nworld, -1, 3)),
        ("xquat", mj_data.xquat, (env.data_wp.nworld, -1, 4)),
        ("xmat", mj_data.xmat, (env.data_wp.nworld, -1, 9)),
        ("xipos", mj_data.xipos, (env.data_wp.nworld, -1, 3)),
        ("ximat", mj_data.ximat, (env.data_wp.nworld, -1, 9)),
        # Geometry positions
        ("geom_xpos", mj_data.geom_xpos, (env.data_wp.nworld, -1, 3)),
        ("geom_xmat", mj_data.geom_xmat, (env.data_wp.nworld, -1, 9)),
        ("site_xpos", mj_data.site_xpos, (env.data_wp.nworld, -1, 3)),
        ("site_xmat", mj_data.site_xmat, (env.data_wp.nworld, -1, 9)),
        # Body dynamics (spatial vectors)
        ("cacc", mj_data.cacc, (env.data_wp.nworld, -1, 6)),
        ("cfrc_int", mj_data.cfrc_int, (env.data_wp.nworld, -1, 6)),
        ("cfrc_ext", mj_data.cfrc_ext, (env.data_wp.nworld, -1, 6)),
        # Sensor data
        ("sensordata", mj_data.sensordata, (env.data_wp.nworld, -1)),
        # Actuator data
        ("actuator_length", mj_data.actuator_length, (env.data_wp.nworld, -1)),
        ("actuator_velocity", mj_data.actuator_velocity, (env.data_wp.nworld, -1)),
        ("actuator_force", mj_data.actuator_force, (env.data_wp.nworld, -1)),
        # Tendon data
        ("ten_length", mj_data.ten_length, (env.data_wp.nworld, -1)),
        ("ten_velocity", mj_data.ten_velocity, (env.data_wp.nworld, -1)),
    ]

    # Contact struct fields - these need special handling
    contact_fields = [
        ("dist", "contact.dist"),
        ("pos", "contact.pos"),
        ("frame", "contact.frame"),
        ("includemargin", "contact.includemargin"),
        ("friction", "contact.friction"),
        ("solref", "contact.solref"),
        ("solreffriction", "contact.solreffriction"),
        ("solimp", "contact.solimp"),
        ("dim", "contact.dim"),
        ("geom", "contact.geom"),
        ("efc_address", "contact.efc_address"),
        ("worldid", "contact.worldid"),
    ]

    # Constraint (efc) fields - these are direct fields on mj_data, not nested in a struct
    efc_fields = [
        ("efc_type", "efc.type"),
        ("efc_id", "efc.id"),
        ("efc_J", "efc.J"),
        ("efc_pos", "efc.pos"),
        ("efc_margin", "efc.margin"),
        ("efc_D", "efc.D"),
        ("efc_vel", "efc.vel"),
        ("efc_aref", "efc.aref"),
        ("efc_frictionloss", "efc.frictionloss"),
        ("efc_force", "efc.force"),
    ]

    # Copy data to all environments
    for field_name, source_data, target_shape in fields:
        # Skip if field doesn't exist in either source or destination
        if not hasattr(mj_data, field_name) or not hasattr(env.data_wp, field_name):
            continue

        source_data_np = np.array(source_data, dtype=np.float32)
        tensor = torch.from_numpy(source_data_np).to(config.device)

        # Handle scalar time field
        if tensor.dim() == 0:
            tensor = tensor.unsqueeze(0)

        # Reshape tensor to match target shape
        if len(target_shape) == 2:
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(0).repeat(target_shape[0], 1)
            elif tensor.dim() == 2:
                tensor = tensor.unsqueeze(0).repeat(target_shape[0], 1, 1).squeeze(-1)
        elif len(target_shape) == 3:
            if tensor.dim() == 1:
                # For 1D data that needs to be 3D
                tensor = (
                    tensor.unsqueeze(0)
                    .unsqueeze(-1)
                    .repeat(target_shape[0], 1, target_shape[2])
                )
            elif tensor.dim() == 2:
                tensor = tensor.unsqueeze(0).repeat(target_shape[0], 1, 1)
            elif tensor.dim() == 3:
                tensor = tensor.unsqueeze(0).repeat(target_shape[0], 1, 1, 1).squeeze(1)
        elif len(target_shape) == 4:
            tensor = tensor.unsqueeze(0).repeat(target_shape[0], 1, 1, 1)

        wp.copy(getattr(env.data_wp, field_name), wp.from_torch(tensor))

    # Handle contact struct fields
    for mj_field, wp_field in contact_fields:
        if hasattr(mj_data.contact, mj_field):
            source_data = getattr(mj_data.contact, mj_field)
            source_data_np = np.array(source_data, dtype=np.float32)
            tensor = torch.from_numpy(source_data_np).to(config.device)

            # Handle scalar fields
            if tensor.dim() == 0:
                tensor = tensor.unsqueeze(0)

            # Reshape for batched environments
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(0).repeat(env.data_wp.nworld, 1)
            elif tensor.dim() == 2:
                tensor = tensor.unsqueeze(0).repeat(env.data_wp.nworld, 1, 1)
            elif tensor.dim() == 3:
                tensor = tensor.unsqueeze(0).repeat(env.data_wp.nworld, 1, 1, 1)

            # Get the destination field using nested attribute access
            dst_obj = env.data_wp
            for attr in wp_field.split("."):
                dst_obj = getattr(dst_obj, attr)
            wp.copy(dst_obj, wp.from_torch(tensor))

    # Handle efc fields - these are direct fields on mj_data
    for mj_field, wp_field in efc_fields:
        if hasattr(mj_data, mj_field):
            source_data = getattr(mj_data, mj_field)
            source_data_np = np.array(source_data, dtype=np.float32)
            tensor = torch.from_numpy(source_data_np).to(config.device)

            # Handle scalar fields
            if tensor.dim() == 0:
                tensor = tensor.unsqueeze(0)

            # Reshape for batched environments
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(0).repeat(env.data_wp.nworld, 1)
            elif tensor.dim() == 2:
                tensor = tensor.unsqueeze(0).repeat(env.data_wp.nworld, 1, 1)
            elif tensor.dim() == 3:
                tensor = tensor.unsqueeze(0).repeat(env.data_wp.nworld, 1, 1, 1)

            # Get the destination field using nested attribute access
            dst_obj = env.data_wp
            for attr in wp_field.split("."):
                dst_obj = getattr(dst_obj, attr)
            wp.copy(dst_obj, wp.from_torch(tensor))

    return env


def copy_sample_state(
    config: Config, env: MJWPEnv, src_indices: torch.Tensor, dst_indices: torch.Tensor
):
    """Copy simulation state from source samples to destination samples.

    Args:
        config: Config
        env: MJWPEnv environment
        src_indices: Tensor of shape (n,) containing source sample indices
        dst_indices: Tensor of shape (n,) containing destination sample indices
    """
    # Convert to numpy for indexing
    src_idx = src_indices.cpu().numpy()
    dst_idx = dst_indices.cpu().numpy()

    # Get all state data as torch tensors
    qpos = wp.to_torch(env.data_wp.qpos)
    qvel = wp.to_torch(env.data_wp.qvel)
    qacc = wp.to_torch(env.data_wp.qacc)
    time_arr = wp.to_torch(env.data_wp.time)
    ctrl = wp.to_torch(env.data_wp.ctrl)
    act = wp.to_torch(env.data_wp.act)
    act_dot = wp.to_torch(env.data_wp.act_dot)
    qacc_warmstart = wp.to_torch(env.data_wp.qacc_warmstart)
    qfrc_applied = wp.to_torch(env.data_wp.qfrc_applied)
    xfrc_applied = wp.to_torch(env.data_wp.xfrc_applied)
    energy = wp.to_torch(env.data_wp.energy)
    mocap_pos = wp.to_torch(env.data_wp.mocap_pos)
    mocap_quat = wp.to_torch(env.data_wp.mocap_quat)
    xpos = wp.to_torch(env.data_wp.xpos)
    xquat = wp.to_torch(env.data_wp.xquat)
    xmat = wp.to_torch(env.data_wp.xmat)
    xipos = wp.to_torch(env.data_wp.xipos)
    ximat = wp.to_torch(env.data_wp.ximat)
    geom_xpos = wp.to_torch(env.data_wp.geom_xpos)
    geom_xmat = wp.to_torch(env.data_wp.geom_xmat)
    site_xpos = wp.to_torch(env.data_wp.site_xpos)
    site_xmat = wp.to_torch(env.data_wp.site_xmat)
    cacc = wp.to_torch(env.data_wp.cacc)
    cfrc_int = wp.to_torch(env.data_wp.cfrc_int)
    cfrc_ext = wp.to_torch(env.data_wp.cfrc_ext)
    sensordata = wp.to_torch(env.data_wp.sensordata)
    actuator_length = wp.to_torch(env.data_wp.actuator_length)
    actuator_velocity = wp.to_torch(env.data_wp.actuator_velocity)
    actuator_force = wp.to_torch(env.data_wp.actuator_force)
    ten_length = wp.to_torch(env.data_wp.ten_length)
    ten_velocity = wp.to_torch(env.data_wp.ten_velocity)

    # Copy from src to dst
    qpos[dst_idx] = qpos[src_idx]
    qvel[dst_idx] = qvel[src_idx]
    qacc[dst_idx] = qacc[src_idx]
    time_arr[dst_idx] = time_arr[src_idx]
    ctrl[dst_idx] = ctrl[src_idx]
    act[dst_idx] = act[src_idx]
    act_dot[dst_idx] = act_dot[src_idx]
    qacc_warmstart[dst_idx] = qacc_warmstart[src_idx]
    qfrc_applied[dst_idx] = qfrc_applied[src_idx]
    xfrc_applied[dst_idx] = xfrc_applied[src_idx]
    energy[dst_idx] = energy[src_idx]
    mocap_pos[dst_idx] = mocap_pos[src_idx]
    mocap_quat[dst_idx] = mocap_quat[src_idx]
    xpos[dst_idx] = xpos[src_idx]
    xquat[dst_idx] = xquat[src_idx]
    xmat[dst_idx] = xmat[src_idx]
    xipos[dst_idx] = xipos[src_idx]
    ximat[dst_idx] = ximat[src_idx]
    geom_xpos[dst_idx] = geom_xpos[src_idx]
    geom_xmat[dst_idx] = geom_xmat[src_idx]
    site_xpos[dst_idx] = site_xpos[src_idx]
    site_xmat[dst_idx] = site_xmat[src_idx]
    cacc[dst_idx] = cacc[src_idx]
    cfrc_int[dst_idx] = cfrc_int[src_idx]
    cfrc_ext[dst_idx] = cfrc_ext[src_idx]
    sensordata[dst_idx] = sensordata[src_idx]
    actuator_length[dst_idx] = actuator_length[src_idx]
    actuator_velocity[dst_idx] = actuator_velocity[src_idx]
    actuator_force[dst_idx] = actuator_force[src_idx]
    ten_length[dst_idx] = ten_length[src_idx]
    ten_velocity[dst_idx] = ten_velocity[src_idx]

    reward_cache = getattr(env, "_reward_cache", None)
    if reward_cache is not None:
        for key, value in reward_cache.items():
            if isinstance(value, torch.Tensor) and value.shape[0] == env.num_worlds:
                value[dst_idx] = value[src_idx]

    # Copy back to warp arrays
    wp.copy(env.data_wp.qpos, wp.from_torch(qpos))
    wp.copy(env.data_wp.qvel, wp.from_torch(qvel))
    wp.copy(env.data_wp.qacc, wp.from_torch(qacc))
    wp.copy(env.data_wp.time, wp.from_torch(time_arr))
    wp.copy(env.data_wp.ctrl, wp.from_torch(ctrl))
    wp.copy(env.data_wp.act, wp.from_torch(act))
    wp.copy(env.data_wp.act_dot, wp.from_torch(act_dot))
    wp.copy(env.data_wp.qacc_warmstart, wp.from_torch(qacc_warmstart))
    wp.copy(env.data_wp.qfrc_applied, wp.from_torch(qfrc_applied))
    wp.copy(env.data_wp.xfrc_applied, wp.from_torch(xfrc_applied))
    wp.copy(env.data_wp.energy, wp.from_torch(energy))
    wp.copy(env.data_wp.mocap_pos, wp.from_torch(mocap_pos))
    wp.copy(env.data_wp.mocap_quat, wp.from_torch(mocap_quat))
    wp.copy(env.data_wp.xpos, wp.from_torch(xpos))
    wp.copy(env.data_wp.xquat, wp.from_torch(xquat))
    wp.copy(env.data_wp.xmat, wp.from_torch(xmat))
    wp.copy(env.data_wp.xipos, wp.from_torch(xipos))
    wp.copy(env.data_wp.ximat, wp.from_torch(ximat))
    wp.copy(env.data_wp.geom_xpos, wp.from_torch(geom_xpos))
    wp.copy(env.data_wp.geom_xmat, wp.from_torch(geom_xmat))
    wp.copy(env.data_wp.site_xpos, wp.from_torch(site_xpos))
    wp.copy(env.data_wp.site_xmat, wp.from_torch(site_xmat))
    wp.copy(env.data_wp.cacc, wp.from_torch(cacc))
    wp.copy(env.data_wp.cfrc_int, wp.from_torch(cfrc_int))
    wp.copy(env.data_wp.cfrc_ext, wp.from_torch(cfrc_ext))
    wp.copy(env.data_wp.sensordata, wp.from_torch(sensordata))
    wp.copy(env.data_wp.actuator_length, wp.from_torch(actuator_length))
    wp.copy(env.data_wp.actuator_velocity, wp.from_torch(actuator_velocity))
    wp.copy(env.data_wp.actuator_force, wp.from_torch(actuator_force))
    wp.copy(env.data_wp.ten_length, wp.from_torch(ten_length))
    wp.copy(env.data_wp.ten_velocity, wp.from_torch(ten_velocity))


def _copy_state(src: mjwarp.Data, dst: mjwarp.Data):
    """Copy the state from src to dst

    TODO: this function is a temporary solution for domain randomization. A better way should be defining a new warp kernel to update simulation parameter accordingly.

    Args:
        src: mjwarp.Data
            the source data to be copied from
        dst: mjwarp.Data
            the destination data to be copied to
    """
    # Core state variables
    wp.copy(dst.qpos, src.qpos)
    wp.copy(dst.qvel, src.qvel)
    wp.copy(dst.qacc, src.qacc)
    wp.copy(dst.time, src.time)
    wp.copy(dst.ctrl, src.ctrl)
    wp.copy(dst.act, src.act)
    wp.copy(dst.act_dot, src.act_dot)
    wp.copy(dst.qacc_warmstart, src.qacc_warmstart)

    # Forces and applied forces
    wp.copy(dst.qfrc_applied, src.qfrc_applied)
    wp.copy(dst.xfrc_applied, src.xfrc_applied)

    # Energy tracking
    wp.copy(dst.energy, src.energy)

    # Mocap data
    wp.copy(dst.mocap_pos, src.mocap_pos)
    wp.copy(dst.mocap_quat, src.mocap_quat)

    # Spatial transformations
    wp.copy(dst.xpos, src.xpos)
    wp.copy(dst.xquat, src.xquat)
    wp.copy(dst.xmat, src.xmat)
    wp.copy(dst.xipos, src.xipos)
    wp.copy(dst.ximat, src.ximat)

    # Geometry positions
    wp.copy(dst.geom_xpos, src.geom_xpos)
    wp.copy(dst.geom_xmat, src.geom_xmat)
    wp.copy(dst.site_xpos, src.site_xpos)
    wp.copy(dst.site_xmat, src.site_xmat)

    # Camera and lighting (if present)
    if hasattr(src, "cam_xpos") and hasattr(dst, "cam_xpos"):
        wp.copy(dst.cam_xpos, src.cam_xpos)
        wp.copy(dst.cam_xmat, src.cam_xmat)
    if hasattr(src, "light_xpos") and hasattr(dst, "light_xpos"):
        wp.copy(dst.light_xpos, src.light_xpos)
        wp.copy(dst.light_xdir, src.light_xdir)

    # Body dynamics
    wp.copy(dst.cacc, src.cacc)
    wp.copy(dst.cfrc_int, src.cfrc_int)
    wp.copy(dst.cfrc_ext, src.cfrc_ext)

    # Sensor data
    wp.copy(dst.sensordata, src.sensordata)

    # Actuator data
    wp.copy(dst.actuator_length, src.actuator_length)
    wp.copy(dst.actuator_velocity, src.actuator_velocity)
    wp.copy(dst.actuator_force, src.actuator_force)

    # Tendon data
    wp.copy(dst.ten_length, src.ten_length)
    wp.copy(dst.ten_velocity, src.ten_velocity)

    # Contact struct - copy all fields
    wp.copy(dst.contact.dist, src.contact.dist)
    wp.copy(dst.contact.pos, src.contact.pos)
    wp.copy(dst.contact.frame, src.contact.frame)
    wp.copy(dst.contact.includemargin, src.contact.includemargin)
    wp.copy(dst.contact.friction, src.contact.friction)
    wp.copy(dst.contact.solref, src.contact.solref)
    wp.copy(dst.contact.solreffriction, src.contact.solreffriction)
    wp.copy(dst.contact.solimp, src.contact.solimp)
    wp.copy(dst.contact.dim, src.contact.dim)
    wp.copy(dst.contact.geom, src.contact.geom)
    wp.copy(dst.contact.efc_address, src.contact.efc_address)
    wp.copy(dst.contact.worldid, src.contact.worldid)

    # Constraint (efc) struct - copy all fields
    wp.copy(dst.efc.type, src.efc.type)
    wp.copy(dst.efc.id, src.efc.id)
    wp.copy(dst.efc.J, src.efc.J)
    wp.copy(dst.efc.pos, src.efc.pos)
    wp.copy(dst.efc.margin, src.efc.margin)
    wp.copy(dst.efc.D, src.efc.D)
    wp.copy(dst.efc.vel, src.efc.vel)
    wp.copy(dst.efc.aref, src.efc.aref)
    wp.copy(dst.efc.frictionloss, src.efc.frictionloss)
    wp.copy(dst.efc.force, src.efc.force)
    # Note: The workspace fields (Jaref, Ma, grad, etc.) are typically not needed for state transfer
    # as they are recomputed during solving, but include if needed:
    # wp.copy(dst.efc.Jaref, src.efc.Jaref)
    # wp.copy(dst.efc.Ma, src.efc.Ma)
    # wp.copy(dst.efc.grad, src.efc.grad)
    # ... (other workspace fields)
    #
    return dst
