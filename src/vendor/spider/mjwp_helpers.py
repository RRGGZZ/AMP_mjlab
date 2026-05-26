"""Shared MJWP helper utilities used by runtime scripts and learned policies."""

from __future__ import annotations

import numpy as np
import mujoco
import torch

from src.vendor.spider.config import Config


def _extract_yaw_from_xmat_np(xmat_flat: np.ndarray) -> np.ndarray:
    xmat_flat = np.asarray(xmat_flat, dtype=np.float32).reshape(-1, 9)
    return np.arctan2(xmat_flat[:, 3], xmat_flat[:, 0])


def _mean_yaw_np(yaw: np.ndarray) -> float:
    return float(np.arctan2(np.sin(yaw).mean(), np.cos(yaw).mean()))


def _world_to_yaw_local_np(vec: np.ndarray, yaw: float) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    c = np.cos(yaw).astype(np.float32)
    s = np.sin(yaw).astype(np.float32)
    out = vec.copy()
    out[..., 0] = c * vec[..., 0] + s * vec[..., 1]
    out[..., 1] = -s * vec[..., 0] + c * vec[..., 1]
    return out


def _get_contact_anchor_ids(config: Config) -> tuple[np.ndarray, str]:
    site_ids = np.asarray(getattr(config, "contact_site_ids", []), dtype=np.int64)
    if site_ids.size > 0:
        return site_ids, "site"
    body_ids = np.asarray(getattr(config, "contact_body_ids", []), dtype=np.int64)
    if body_ids.size > 0:
        return body_ids, "body"
    return np.asarray([], dtype=np.int64), "none"


def _get_contact_anchor_pose_np(
    mj_data: mujoco.MjData,
    anchor_ids: np.ndarray,
    anchor_type: str,
) -> tuple[np.ndarray, np.ndarray]:
    if anchor_type == "site":
        anchor_pos = np.asarray(mj_data.site_xpos[anchor_ids], dtype=np.float32)
        anchor_yaw = _extract_yaw_from_xmat_np(mj_data.site_xmat[anchor_ids])
        return anchor_pos, anchor_yaw
    if anchor_type == "body":
        anchor_pos = np.asarray(mj_data.xpos[anchor_ids], dtype=np.float32)
        anchor_yaw = _extract_yaw_from_xmat_np(mj_data.xmat[anchor_ids])
        return anchor_pos, anchor_yaw
    raise ValueError(f"Unsupported contact anchor type: {anchor_type}")


def compute_reference_contact_positions(
    mj_model: mujoco.MjModel,
    qpos_ref: torch.Tensor,
    config: Config,
) -> torch.Tensor:
    """Compute anchor positions used by Spider contact rewards.

    Prefer explicit contact sites when the robot asset provides them; otherwise
    fall back to support-foot body frames such as toeLeft/toeRight.
    """
    anchor_ids, anchor_type = _get_contact_anchor_ids(config)
    if anchor_ids.size == 0:
        raise ValueError(
            "No contact anchors available; expected contact_site_ids or contact_body_ids."
        )

    mj_data = mujoco.MjData(mj_model)
    qpos_ref_np = qpos_ref.detach().cpu().numpy()
    contact_pos_ref = np.zeros((qpos_ref_np.shape[0], anchor_ids.shape[0], 3), dtype=np.float32)

    for idx, qpos_i in enumerate(qpos_ref_np):
        mj_data.qpos[:] = qpos_i
        mujoco.mj_forward(mj_model, mj_data)
        anchor_pos, _anchor_yaw = _get_contact_anchor_pose_np(
            mj_data, anchor_ids, anchor_type
        )
        contact_pos_ref[idx] = anchor_pos

    return torch.from_numpy(contact_pos_ref).to(
        device=qpos_ref.device, dtype=torch.float32
    )


def compute_reference_com_support_states(
    mj_model: mujoco.MjModel,
    qpos_ref: torch.Tensor,
    contact_ref: torch.Tensor,
    config: Config,
    sim_dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute support-relative CoM position/velocity/angular-momentum references."""
    body_mass = np.asarray(mj_model.body_mass, dtype=np.float32)
    total_mass = float(body_mass.sum())
    if total_mass <= 1e-6:
        raise ValueError("Total body mass is zero; cannot compute reference CoM.")

    mj_data = mujoco.MjData(mj_model)
    qpos_ref_np = qpos_ref.detach().cpu().numpy()
    contact_ref_np = contact_ref.detach().cpu().numpy()
    anchor_ids_np, anchor_type = _get_contact_anchor_ids(config)
    if anchor_ids_np.size == 0:
        raise ValueError(
            "No support anchors available for CoM tracking; expected contact_site_ids or contact_body_ids."
        )

    com_rel_local_ref = np.zeros((qpos_ref_np.shape[0], 3), dtype=np.float32)
    support_pos_prev = None
    support_yaw_prev = 0.0
    for idx, qpos_i in enumerate(qpos_ref_np):
        mj_data.qpos[:] = qpos_i
        mujoco.mj_forward(mj_model, mj_data)
        com_world = (
            np.asarray(mj_data.xipos, dtype=np.float32) * body_mass[:, None]
        ).sum(axis=0) / total_mass

        active_mask = contact_ref_np[idx, : len(anchor_ids_np)] > 0.5
        active_anchor_ids = anchor_ids_np[active_mask]
        if active_anchor_ids.size == 0:
            if support_pos_prev is None:
                active_anchor_ids = anchor_ids_np
            else:
                support_pos = support_pos_prev
                support_yaw = support_yaw_prev
                com_rel_local_ref[idx] = _world_to_yaw_local_np(
                    com_world - support_pos, support_yaw
                )
                continue

        support_anchor_pos, support_yaw_arr = _get_contact_anchor_pose_np(
            mj_data, active_anchor_ids, anchor_type
        )
        support_pos = support_anchor_pos.mean(axis=0)
        support_yaw = _mean_yaw_np(support_yaw_arr)
        support_pos_prev = support_pos
        support_yaw_prev = support_yaw
        com_rel_local_ref[idx] = _world_to_yaw_local_np(
            com_world - support_pos,
            support_yaw,
        )

    com_vel_local_ref = np.zeros_like(com_rel_local_ref)
    if com_rel_local_ref.shape[0] > 1:
        com_vel_local_ref[1:-1] = (com_rel_local_ref[2:] - com_rel_local_ref[:-2]) / (
            2.0 * sim_dt
        )
        com_vel_local_ref[0] = (com_rel_local_ref[1] - com_rel_local_ref[0]) / sim_dt
        com_vel_local_ref[-1] = (com_rel_local_ref[-1] - com_rel_local_ref[-2]) / sim_dt

    com_angmom_local_ref = np.cross(com_rel_local_ref, com_vel_local_ref)
    return (
        torch.from_numpy(com_rel_local_ref).to(
            device=qpos_ref.device, dtype=torch.float32
        ),
        torch.from_numpy(com_vel_local_ref).to(
            device=qpos_ref.device, dtype=torch.float32
        ),
        torch.from_numpy(com_angmom_local_ref).to(
            device=qpos_ref.device, dtype=torch.float32
        ),
    )


def compute_reference_foot_flatness_states(
    mj_model: mujoco.MjModel,
    qpos_ref: torch.Tensor,
    foot_flat_site_ids: list[int],
) -> torch.Tensor:
    """Compute per-foot heel/toe height differences for reference tracking."""
    if len(foot_flat_site_ids) < 4:
        raise ValueError(
            "foot_flat_site_ids must contain [left_heel, left_toe, right_heel, right_toe]."
        )

    mj_data = mujoco.MjData(mj_model)
    qpos_ref_np = qpos_ref.detach().cpu().numpy()
    probe_site_ids = np.asarray(foot_flat_site_ids[:4], dtype=np.int64)
    foot_flat_ref = np.zeros((qpos_ref_np.shape[0], 2), dtype=np.float32)

    for idx, qpos_i in enumerate(qpos_ref_np):
        mj_data.qpos[:] = qpos_i
        mujoco.mj_forward(mj_model, mj_data)
        probe_pos = np.asarray(mj_data.site_xpos[probe_site_ids], dtype=np.float32)
        foot_flat_ref[idx, 0] = probe_pos[1, 2] - probe_pos[0, 2]
        foot_flat_ref[idx, 1] = probe_pos[3, 2] - probe_pos[2, 2]

    return torch.from_numpy(foot_flat_ref).to(
        device=qpos_ref.device, dtype=torch.float32
    )


def extend_reference_data_for_rewards(
    config: Config,
    mj_model: mujoco.MjModel,
    ref_data: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Append reward-specific reference tensors to the runtime reference tuple."""
    qpos_ref, qvel_ref, ctrl_ref, contact_ref, contact_pos_ref = ref_data[:5]
    if config.contact_rew_scale > 0.0:
        anchor_ids_np, _anchor_type = _get_contact_anchor_ids(config)
        expected_num_contacts = int(anchor_ids_np.shape[0])
        needs_contact_pos_ref = (
            expected_num_contacts > 0
            and (
                contact_pos_ref.ndim != 3
                or contact_pos_ref.shape[1] != expected_num_contacts
                or not torch.count_nonzero(contact_pos_ref).item()
            )
        )
        if needs_contact_pos_ref:
            contact_pos_ref = compute_reference_contact_positions(
                mj_model, qpos_ref, config
            )
            ref_data = (qpos_ref, qvel_ref, ctrl_ref, contact_ref, contact_pos_ref)
    extra_ref_tensors: list[torch.Tensor] = []
    if (
        config.com_tracking_rew_scale > 0.0
        or config.com_vel_tracking_rew_scale > 0.0
        or config.com_angmom_tracking_rew_scale > 0.0
    ) and config.embodiment_type in ["humanoid", "humanoid_object"]:
        com_ref_local, com_vel_ref_local, com_angmom_ref_local = (
            compute_reference_com_support_states(
                mj_model,
                qpos_ref,
                contact_ref,
                config,
                config.sim_dt,
            )
        )
        extra_ref_tensors.extend(
            [com_ref_local, com_vel_ref_local, com_angmom_ref_local]
        )
    if config.foot_flat_rew_scale > 0.0 and config.embodiment_type in [
        "humanoid",
        "humanoid_object",
    ]:
        foot_flat_ref = compute_reference_foot_flatness_states(
            mj_model,
            qpos_ref,
            config.foot_flat_site_ids,
        )
        extra_ref_tensors.append(foot_flat_ref)
    if extra_ref_tensors:
        return (*ref_data, *extra_ref_tensors)
    return ref_data


def build_env_params_list(
    config: Config,
    mj_model: mujoco.MjModel,
) -> list[list[dict]]:
    """Rebuild the optimization annealing schedule used by MJWP rollouts."""
    contact_guidance_enabled = (
        config.contact_guidance and len(config.object_actuator_ids) > 0
    )
    if config.num_dr == 0:
        xy_offset_list = [0.0]
        pair_margin_list = [0.0]
    else:
        xy_offset_list = np.linspace(
            config.xy_offset_range[0],
            config.xy_offset_range[1],
            config.num_dr,
        )
        pair_margin_list = np.linspace(
            config.pair_margin_range[0],
            config.pair_margin_range[1],
            config.num_dr,
        )

    kp_schedule: list[np.ndarray] = []
    kd_schedule: list[np.ndarray] = []
    if contact_guidance_enabled and config.max_num_iterations > 0:
        actuator_names = config.object_actuator_names
        if not actuator_names:
            actuator_names = [
                mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, int(aid))
                for aid in config.object_actuator_ids
            ]
        base_kp = np.array(
            [
                (
                    config.init_rot_actuator_gain
                    if ("_rot_" in (name or ""))
                    else config.init_pos_actuator_gain
                )
                for name in actuator_names
            ],
            dtype=np.float32,
        )
        base_kd = np.array(
            [
                (
                    config.init_rot_actuator_bias
                    if ("_rot_" in (name or ""))
                    else config.init_pos_actuator_bias
                )
                for name in actuator_names
            ],
            dtype=np.float32,
        )
        for i in range(config.max_num_iterations):
            decay = float(config.guidance_decay_ratio) ** i
            kp_i = base_kp * decay
            kd_i = base_kd * decay
            if i == config.max_num_iterations - 1:
                kp_i = np.zeros_like(base_kp, dtype=np.float32)
                kd_i = np.zeros_like(base_kd, dtype=np.float32)
            kp_schedule.append(kp_i)
            kd_schedule.append(kd_i)

    env_params_list = []
    dr_count = max(int(config.num_dr), 1)
    for i in range(config.max_num_iterations):
        env_params = []
        for j in range(dr_count):
            params = {
                "xy_offset": float(xy_offset_list[j]),
                "pair_margin": float(pair_margin_list[j]),
            }
            if contact_guidance_enabled and kp_schedule:
                params["kp"] = kp_schedule[i]
                params["kd"] = kd_schedule[i]
            env_params.append(params)
        env_params_list.append(env_params)
    return env_params_list
