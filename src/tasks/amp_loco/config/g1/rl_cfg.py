"""RL configuration for Unitree G1 AMP locomotion task."""

import os
from dataclasses import dataclass, field
from typing import List

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

# AMP motion data directory (npz files)
_MOTION_DATA_DIR = os.path.join(
  os.path.dirname(os.path.abspath(__file__)),
  os.pardir, os.pardir, os.pardir, os.pardir, os.pardir,
  "src", "assets", "motions", "g1", "amp",
)


@dataclass
class RslRlAmpRunnerCfg(RslRlOnPolicyRunnerCfg):
  """Extended runner config with AMP-specific parameters."""
  amp_reward_coef: float = 0.1
  amp_motion_files: str = ""
  amp_num_preload_transitions: int = 200000
  amp_task_reward_lerp: float = 0.75
  amp_discr_hidden_dims: List[int] = field(default_factory=lambda: [1024, 512, 256])
  min_normalized_std: List[float] = field(default_factory=lambda: [0.05] * 29)
  amp_body_names: tuple = ()
  amp_anchor_name: str = ""
  mpc_adv: dict = field(default_factory=dict)


def g1_amp_ppo_runner_cfg() -> RslRlAmpRunnerCfg:
  """Create RL runner configuration for Unitree G1 AMP locomotion task."""
  return RslRlAmpRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
      class_name="AMPPPO",
    ),
    experiment_name="g1_amp_locomotion",
    logger="tensorboard",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=100001,
    # AMP parameters
    amp_reward_coef=0.1,
    amp_motion_files=os.path.normpath(_MOTION_DATA_DIR),
    amp_num_preload_transitions=200000,
    amp_task_reward_lerp=0.75,
    amp_discr_hidden_dims=[1024, 512, 256],
    min_normalized_std=[0.05] * 29,
    amp_body_names=(
      "pelvis",
      "left_hip_roll_link",
      "left_knee_link",
      "left_ankle_roll_link",
      "right_hip_roll_link",
      "right_knee_link",
      "right_ankle_roll_link",
      "left_shoulder_roll_link",
      "left_elbow_link",
      "left_wrist_yaw_link",
      "right_shoulder_roll_link",
      "right_elbow_link",
      "right_wrist_yaw_link",
    ),
    amp_anchor_name="torso_link",
    mpc_adv={
      "enabled": True,
      "reward_coef": 0.05,
      "discr_hidden_dims": [512, 256, 128],
      "replay_buffer_size": 100000,
      "loss_coef": 1.0,
      "grad_penalty": 10.0,
      "use_spider": True,
      "strict_spider": False,
      "fallback_to_reference_ctrl": True,
      "query_stride": 4,
      "max_envs": 16,
      "action_clip": 10.0,
      "guidance_action_clip": 10.0,
      "reward_decay_steps": 0,
      "min_reward_scale": 1.0,
      "robot_type": "g1",
      "embodiment_type": "humanoid",
      "ctrl_dt": 0.02,
      "knot_dt": 0.02,
      "trace_dt": 0.01,
      "horizon": 0.4,
      "num_samples": 512,
      "max_num_iterations": 4,
      "temperature": 0.6,
      "contact_body_names": ["left_ankle_roll_link", "right_ankle_roll_link"],
      "contact_rew_scale": 0.0,
    },
  )
