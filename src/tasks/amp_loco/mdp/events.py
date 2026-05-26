from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

from src.tasks.amp_loco.ampmotion_loader import MotionLoader
from src.tasks.amp_loco.mdp.terminations import DelayedTerminationManager

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


class MotionResetManager:
    """Manages motion frame data and delayed-reset logic for AMP environments."""

    _instance: MotionResetManager | None = None

    def __init__(self) -> None:
        self.walk_run_frames: dict[str, dict[str, torch.Tensor]] = {}
        self.recovery_frames: dict[str, dict[str, torch.Tensor]] = {}
        self.walk_run_motions: dict[str, list[dict]] = {}
        self.recovery_motions: dict[str, list[dict]] = {}
        self.motion_clip_ids: torch.Tensor | None = None
        self.motion_frame_ids: torch.Tensor | None = None
        self.motion_is_recovery: torch.Tensor | None = None
        self.motion_dirs_by_env: list[str] = []

    @classmethod
    def get(cls) -> MotionResetManager:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def init(
        self,
        env: ManagerBasedRlEnv,
        motion_dir: str,
        recovery_dir: str | None = None,
    ) -> None:
        if motion_dir in self.walk_run_frames:
            return

        loader = MotionLoader(
            motion_dir=motion_dir,
            tgt_body_indexes=[],
            tgt_anchor_indexes=0,
            feet_indexes=0,
            device=str(env.device),
            recovery_dir=recovery_dir,
        )

        self.walk_run_motions[motion_dir] = loader.motion_data
        self.walk_run_frames[motion_dir] = self._concat_frames(loader.motion_data)
        motion_count = self.walk_run_frames[motion_dir]["root_pos"].shape[0]
        print(f"[MotionResetManager] Loaded {len(loader.motion_data)} clips, {motion_count} frames from {motion_dir}")

        if loader.motion_data_recovery:
            self.recovery_motions[motion_dir] = loader.motion_data_recovery
            self.recovery_frames[motion_dir] = self._concat_frames(loader.motion_data_recovery)
            recovery_count = self.recovery_frames[motion_dir]["root_pos"].shape[0]
            print(f"[MotionResetManager] Loaded {len(loader.motion_data_recovery)} recovery clips, {recovery_count} frames from {recovery_dir}")

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        motion_dir: str,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> None:
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)

        if len(env_ids) == 0:
            return

        # Split into delay envs and normal envs.
        delay_mask = self._get_delay_env_mask(env)
        if delay_mask is not None:
            is_delay = delay_mask[env_ids]
            delay_ids = env_ids[is_delay]
            normal_ids = env_ids[~is_delay]
        else:
            delay_ids = env_ids[:0]  # empty
            normal_ids = env_ids

        # Reset normal envs with walk/run data.
        if len(normal_ids) > 0:
            self._write_reset_state(
                env, normal_ids, motion_dir, self.walk_run_frames[motion_dir], asset_cfg, is_recovery=False
            )

        # Reset delay envs with recovery data (fallback to walk/run if unavailable).
        if len(delay_ids) > 0:
            recovery = self.recovery_frames.get(motion_dir)
            frames = recovery if recovery is not None else self.walk_run_frames[motion_dir]
            self._write_reset_state(
                env, delay_ids, motion_dir, frames, asset_cfg, is_recovery=recovery is not None
            )

    def _get_delay_env_mask(self, env: ManagerBasedRlEnv) -> torch.Tensor | None:
        """Get delay env mask from DelayedTerminationManager if installed."""
        tm = env.termination_manager
        if isinstance(tm, DelayedTerminationManager):
            return tm._delay_env_mask
        return None

    def _write_reset_state(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
        motion_dir: str,
        frames: dict[str, torch.Tensor],
        asset_cfg: SceneEntityCfg,
        is_recovery: bool,
    ) -> None:
        total_frames = frames["root_pos"].shape[0]
        num_reset = len(env_ids)
        idx = torch.randint(0, total_frames, (num_reset,), device=env.device)

        asset: Entity = env.scene[asset_cfg.name]

        # --- Root pose ---
        root_pos = frames["root_pos"][idx]
        root_quat = frames["root_quat"][idx]
        positions = env.scene.env_origins[env_ids].clone()
        positions[:, 2] = root_pos[:, 2]

        root_pose = torch.cat([positions, root_quat], dim=-1)
        asset.write_root_link_pose_to_sim(root_pose, env_ids=env_ids)

        # --- Root velocity ---
        root_vel = torch.cat([frames["root_lin_vel"][idx], frames["root_ang_vel"][idx]], dim=-1)
        asset.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)

        # --- Joint state ---
        joint_pos = frames["joint_pos"][idx]
        joint_vel = frames["joint_vel"][idx]

        soft_joint_pos_limits = asset.data.soft_joint_pos_limits
        assert soft_joint_pos_limits is not None
        joint_pos_limits = soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids]
        joint_pos_clamped = joint_pos[:, asset_cfg.joint_ids].clamp_(
            joint_pos_limits[..., 0], joint_pos_limits[..., 1]
        )

        joint_ids = asset_cfg.joint_ids
        if isinstance(joint_ids, list):
            joint_ids = torch.tensor(joint_ids, device=env.device)

        asset.write_joint_state_to_sim(
            joint_pos_clamped,
            joint_vel[:, asset_cfg.joint_ids],
            env_ids=env_ids,
            joint_ids=joint_ids,
        )

        self._ensure_tracking_buffers(env)
        assert self.motion_clip_ids is not None
        assert self.motion_frame_ids is not None
        assert self.motion_is_recovery is not None
        self.motion_clip_ids[env_ids] = frames["clip_id"][idx].to(torch.long)
        self.motion_frame_ids[env_ids] = frames["frame_id"][idx].to(torch.long)
        self.motion_is_recovery[env_ids] = bool(is_recovery)
        env_ids_cpu = env_ids.detach().cpu().tolist()
        for env_id in env_ids_cpu:
            self.motion_dirs_by_env[int(env_id)] = motion_dir

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _concat_frames(motions: list[dict]) -> dict[str, torch.Tensor]:
        root_pos_list = []
        root_quat_list = []
        root_lin_vel_list = []
        root_ang_vel_list = []
        joint_pos_list = []
        joint_vel_list = []
        clip_id_list = []
        frame_id_list = []
        for clip_id, motion in enumerate(motions):
            num_frames = motion["dof_pos"].shape[0]
            device = motion["dof_pos"].device
            root_pos_list.append(motion["body_pos_w"][:, 0, :])
            root_quat_list.append(motion["body_quat_w"][:, 0, :])
            root_lin_vel_list.append(motion["body_lin_vel_w"][:, 0, :])
            root_ang_vel_list.append(motion["body_ang_vel_w"][:, 0, :])
            joint_pos_list.append(motion["dof_pos"])
            joint_vel_list.append(motion["dof_vel"])
            clip_id_list.append(torch.full((num_frames,), clip_id, device=device, dtype=torch.long))
            frame_id_list.append(torch.arange(num_frames, device=device, dtype=torch.long))
        return {
            "root_pos": torch.cat(root_pos_list, dim=0),
            "root_quat": torch.cat(root_quat_list, dim=0),
            "root_lin_vel": torch.cat(root_lin_vel_list, dim=0),
            "root_ang_vel": torch.cat(root_ang_vel_list, dim=0),
            "joint_pos": torch.cat(joint_pos_list, dim=0),
            "joint_vel": torch.cat(joint_vel_list, dim=0),
            "clip_id": torch.cat(clip_id_list, dim=0),
            "frame_id": torch.cat(frame_id_list, dim=0),
        }

    def get_reference_horizon(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
        horizon_steps: int,
        dt: float,
        motion_dir: str | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Return motion reference frames aligned with each env's reset frame.

        Shapes are ``(num_envs, horizon_steps, ...)``. The x/y root trajectory is
        rebased onto the environment origin while z, orientation, joints, and
        velocities come directly from the selected motion clip.
        """
        if horizon_steps <= 0 or env_ids.numel() == 0:
            return None
        env_ids = env_ids.to(device=env.device, dtype=torch.long)
        self._ensure_tracking_buffers(env)
        assert self.motion_clip_ids is not None
        assert self.motion_frame_ids is not None
        assert self.motion_is_recovery is not None

        roots_pos = []
        roots_quat = []
        roots_lin_vel = []
        roots_ang_vel = []
        joints_pos = []
        joints_vel = []
        valid = []
        offsets_s = torch.arange(horizon_steps, device=env.device, dtype=torch.float32) * float(dt)

        for env_id_t in env_ids.to(torch.long):
            env_id = int(env_id_t.item())
            env_motion_dir = motion_dir or (
                self.motion_dirs_by_env[env_id] if env_id < len(self.motion_dirs_by_env) else ""
            )
            if not env_motion_dir:
                valid.append(False)
                continue
            use_recovery = bool(self.motion_is_recovery[env_id].item())
            motions = self.recovery_motions.get(env_motion_dir) if use_recovery else self.walk_run_motions.get(env_motion_dir)
            if not motions:
                motions = self.walk_run_motions.get(env_motion_dir)
            if not motions:
                valid.append(False)
                continue

            clip_id = int(self.motion_clip_ids[env_id].item())
            clip_id = min(max(clip_id, 0), len(motions) - 1)
            motion = motions[clip_id]
            num_frames = int(motion["dof_pos"].shape[0])
            reset_frame = int(self.motion_frame_ids[env_id].item())
            reset_frame = min(max(reset_frame, 0), num_frames - 1)
            fps = _motion_fps(motion)
            elapsed_s = float(env.episode_length_buf[env_id].item()) * float(env.step_dt)
            frame_ids = reset_frame + torch.round((elapsed_s + offsets_s) * fps).to(torch.long)
            frame_ids = torch.clamp(frame_ids, 0, num_frames - 1)

            root_pos_motion = motion["body_pos_w"][frame_ids, 0, :]
            reset_root_pos = motion["body_pos_w"][reset_frame, 0, :]
            root_pos = root_pos_motion.clone()
            root_pos[:, :2] = (
                env.scene.env_origins[env_id, :2]
                + root_pos_motion[:, :2]
                - reset_root_pos[:2]
            )

            roots_pos.append(root_pos)
            roots_quat.append(motion["body_quat_w"][frame_ids, 0, :])
            roots_lin_vel.append(motion["body_lin_vel_w"][frame_ids, 0, :])
            roots_ang_vel.append(motion["body_ang_vel_w"][frame_ids, 0, :])
            joints_pos.append(motion["dof_pos"][frame_ids])
            joints_vel.append(motion["dof_vel"][frame_ids])
            valid.append(True)

        if not valid or not all(valid):
            return None

        return {
            "root_pos": torch.stack(roots_pos, dim=0),
            "root_quat": torch.stack(roots_quat, dim=0),
            "root_lin_vel": torch.stack(roots_lin_vel, dim=0),
            "root_ang_vel": torch.stack(roots_ang_vel, dim=0),
            "joint_pos": torch.stack(joints_pos, dim=0),
            "joint_vel": torch.stack(joints_vel, dim=0),
            "valid": torch.tensor(valid, device=env.device, dtype=torch.bool),
        }

    def _ensure_tracking_buffers(self, env: ManagerBasedRlEnv) -> None:
        needs_init = (
            self.motion_clip_ids is None
            or self.motion_clip_ids.device != env.device
            or self.motion_clip_ids.numel() != env.num_envs
        )
        if not needs_init:
            return
        self.motion_clip_ids = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.motion_frame_ids = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.motion_is_recovery = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.motion_dirs_by_env = [""] * env.num_envs


def _motion_fps(motion: dict) -> float:
    fps = motion.get("fps", 50.0)
    if isinstance(fps, torch.Tensor):
        return float(fps.flatten()[0].item())
    arr = np.asarray(fps, dtype=np.float32).reshape(-1)
    return float(arr[0]) if arr.size else 50.0


# ------------------------------------------------------------------
# Event callback wrappers (thin delegates to singleton)
# ------------------------------------------------------------------

def init_motion_loader(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    motion_dir: str,
    recovery_dir: str | None = None,
    delay_reset_env_ratio: float = 0.0,
    max_delay_steps: int = 0,
) -> None:
    """Startup event: load motion data and optionally install delayed termination."""
    MotionResetManager.get().init(
        env=env,
        motion_dir=motion_dir,
        recovery_dir=recovery_dir,
    )

    # Install DelayedTerminationManager if requested.
    num_delay = int(env.num_envs * delay_reset_env_ratio)
    if num_delay > 0 and max_delay_steps > 0:
        delay_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        delay_indices = torch.randperm(env.num_envs, device=env.device)[:num_delay]
        delay_mask[delay_indices] = True
        env.termination_manager = DelayedTerminationManager(
            base=env.termination_manager,
            delay_env_mask=delay_mask,
            max_delay_steps=max_delay_steps,
        )
        print(
            "[init_motion_loader] DelayedTerminationManager installed: "
            f"{num_delay}/{env.num_envs} envs, max_delay_steps={max_delay_steps}"
        )


def reset_from_motion_data(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    motion_dir: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Reset event: reset envs from random motion frames, with delay support."""
    MotionResetManager.get().reset(
        env=env,
        env_ids=env_ids,
        motion_dir=motion_dir,
        asset_cfg=asset_cfg,
    )
