# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Define functions to get noise schedule for the optimizer.

Convention:
- All info should be numpy array.

Author: Chaoyi Pan
Date: 2025-08-10
"""

from __future__ import annotations

import loguru
import numpy as np
import torch
import torch.nn.functional as F

from src.vendor.spider.config import Config
from src.vendor.spider.interp import interp


_BAD_REWARD_FALLBACK = -1.0e6


def _finite_float(value, default: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if np.isfinite(value) else default


def _ctrl_bounds_for(config, tensor: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    ctrl_min = getattr(config, "ctrl_min", None)
    ctrl_max = getattr(config, "ctrl_max", None)
    if ctrl_min is None or ctrl_max is None:
        return None, None
    ctrl_min = torch.as_tensor(ctrl_min, dtype=tensor.dtype, device=tensor.device)
    ctrl_max = torch.as_tensor(ctrl_max, dtype=tensor.dtype, device=tensor.device)
    if ctrl_min.numel() != tensor.shape[-1] or ctrl_max.numel() != tensor.shape[-1]:
        return None, None
    return ctrl_min, ctrl_max


def _sanitize_ctrls(config, ctrls: torch.Tensor) -> torch.Tensor:
    if not torch.is_floating_point(ctrls):
        return ctrls
    ctrls = torch.nan_to_num(ctrls, nan=0.0, posinf=0.0, neginf=0.0)
    ctrl_min, ctrl_max = _ctrl_bounds_for(config, ctrls)
    if ctrl_min is not None and ctrl_max is not None:
        ctrls = torch.clamp(ctrls, min=ctrl_min, max=ctrl_max)
    return ctrls


def _sanitize_metric(value: torch.Tensor) -> torch.Tensor:
    if torch.is_floating_point(value):
        return torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
    return value


def _sanitize_rewards(rews: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    nonfinite_mask = ~torch.isfinite(rews)
    if not nonfinite_mask.any():
        return rews, nonfinite_mask
    finite_mask = ~nonfinite_mask
    replacement = (
        rews[finite_mask].min()
        if finite_mask.any()
        else torch.tensor(_BAD_REWARD_FALLBACK, dtype=rews.dtype, device=rews.device)
    )
    return torch.where(nonfinite_mask, replacement, rews), nonfinite_mask


def _sample_ctrls_impl(
    config, ctrls: torch.Tensor, sample_params: dict | None = None
) -> torch.Tensor:
    """Sample control actions from the control signal (implementation).

    Args:
        config: Config
        ctrls: Control actions, shape (horizon_steps, nu)
        sample_params: Optional dict with sampling parameters (e.g., global_noise_scale)

    Returns:
        Control actions, shape (num_samples, horizon_steps, nu)
    """
    # decode sample_params
    sample_params = sample_params or {}
    ctrls = _sanitize_ctrls(config, ctrls)
    global_noise_scale = _finite_float(sample_params.get("global_noise_scale", 1.0), 1.0)
    noise_scale = _sanitize_metric(config.noise_scale)
    # sample knot with shape (num_samples, num_knots, nu)
    knot_samples = (
        torch.randn_like(config.noise_scale, device=config.device)
        * noise_scale
        * global_noise_scale
    )
    # interp to horizon_steps
    delta_ctrl_samples = interp(knot_samples, config.knot_steps)
    # add to ctrls
    ctrls_samples = ctrls + delta_ctrl_samples
    return _sanitize_ctrls(config, ctrls_samples)


# Compiled version (torch.compile requires PyTorch 2.0+)
if hasattr(torch, "compile"):
    _sample_ctrls_compiled = torch.compile(_sample_ctrls_impl)
else:
    _sample_ctrls_compiled = _sample_ctrls_impl


def sample_ctrls(
    config, ctrls: torch.Tensor, sample_params: dict | None = None
) -> torch.Tensor:
    """Sample control actions from the control signal.

    Args:
        config: Config
        ctrls: Control actions, shape (horizon_steps, nu)
        sample_params: Optional dict with sampling parameters (e.g., global_noise_scale)

    Returns:
        Control actions, shape (num_samples, horizon_steps, nu)
    """
    if config.use_torch_compile:
        return _sample_ctrls_compiled(config, ctrls, sample_params)
    else:
        return _sample_ctrls_impl(config, ctrls, sample_params)


def make_rollout_fn(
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
):
    def rollout(
        config: Config,
        env,
        ctrls: torch.Tensor,
        ref_slice: tuple[torch.Tensor, ...],
        env_param: dict,
    ) -> torch.Tensor:
        """Rollout the control actions to get reward

        Args:
            config: Config
            env: Environment
            ctrls: Control actions, shape (horizon_steps, nu)
            ref_slice: Reference slice, shape (nq, nv, nu, ncon, ncon_pos)

        Returns:
            Reward, shape (num_samples,)
            Info: dict, including trace (N, H, n_trace, 3)
        """
        # save initial state
        init_state = save_state(env)

        # save initial env params (active group pointer)
        init_env_param = save_env_params(config, env)

        # select rollout graph/data pointers for this rollout
        env = load_env_params(config, env, env_param)

        # rollout to get reward
        N, H = ctrls.shape[:2]
        trace_list = []
        cum_rew = torch.zeros(N, device=config.device)
        info_list = []
        for t in range(H):
            # step the environment
            step_env(config, env, ctrls[:, t])  # (N, nu)
            # get reward
            ref = [r[t] for r in ref_slice]
            rew, info = (
                get_reward(config, env, ref)
                if t < H - 1
                else get_terminal_reward(config, env, ref)
            )
            rew, _nonfinite_rew = _sanitize_rewards(rew)
            info = {
                k: _sanitize_metric(v) if isinstance(v, torch.Tensor) else v
                for k, v in info.items()
            }
            cum_rew += rew
            # get trace
            trace = _sanitize_metric(get_trace(config, env))
            trace_list.append(trace)
            info_list.append(info)
            # Resampling: replace bad samples with good samples periodically
            terminate = get_terminate(config, env, ref)
            if (
                config.terminate_resample
                and t < H - 1
                and terminate.any()
                and (not terminate.all())
            ):
                # if terminate.all():
                #     # if all terminate, replace low reward samples with high reward samples
                #     # top indices: top 50% samples
                #     good_indices = torch.topk(
                #         cum_rew, k=int(0.5 * config.num_samples), largest=True
                #     ).indices
                #     bad_indices = torch.topk(
                #         cum_rew, k=int(0.5 * config.num_samples), largest=False
                #     ).indices
                # else:
                # bad indices is terminate
                bad_indices = torch.nonzero(terminate).squeeze(-1)
                good_indices = torch.nonzero(~terminate).squeeze(-1)
                # make sure good indices shape is the same as bad indices
                if good_indices.shape[0] > bad_indices.shape[0]:
                    good_indices = good_indices[: bad_indices.shape[0]]
                elif good_indices.shape[0] < bad_indices.shape[0]:
                    random_idx = torch.randint(
                        0, good_indices.shape[0], (bad_indices.shape[0],)
                    )
                    good_indices = good_indices[random_idx]

                # Replace bad sample simulation state with good sample simulation state
                copy_sample_state(config, env, good_indices, bad_indices)

                # Replace bad samples control with good samples (for initial control and current timestep only)
                ctrls[bad_indices, :t] = ctrls[good_indices, :t]

                # Replace bad samples cumulative reward with good samples reward
                cum_rew[bad_indices] = cum_rew[good_indices]

        info_combined = {
            k: torch.stack([info[k] for info in info_list], axis=0)
            for k in info_list[0].keys()
        }
        mean_info = {k: v.mean(axis=0) for k, v in info_combined.items()}
        mean_rew = cum_rew / H

        # reset all envs back to initial state
        env = load_state(env, init_state)

        # reset env params
        env = load_env_params(config, env, init_env_param)

        # get info
        trace_list = torch.stack(trace_list, dim=1)
        info = {
            "trace": trace_list,  # (N, H, n_trace, 3)
            **mean_info,
        }
        return ctrls, mean_rew, terminate, info

    return rollout


def _compute_weights_impl(
    rews: torch.Tensor, num_samples: int, temperature: float
) -> torch.Tensor:
    """Compute softmax weights from rewards (implementation).

    Args:
        rews: Rewards, shape (num_samples,)
        num_samples: Number of samples
        temperature: Temperature for softmax

    Returns:
        Weights, shape (num_samples,)
    """
    # Handle non-finite values and compute weights over N samples.
    rews, nonfinite_mask = _sanitize_rewards(rews)

    # Select top 10% samples for softmax weighting
    top_k = max(1, int(0.1 * num_samples))
    top_indices = torch.topk(rews, k=top_k, largest=True).indices

    # Initialize weights as zeros and compute softmax only for top samples
    weights = torch.zeros_like(rews)
    top_rews = rews[top_indices]
    if top_k == 1:
        top_weights = torch.ones_like(top_rews)
    else:
        top_rews_normalized = (top_rews - top_rews.mean()) / (
            top_rews.std(unbiased=False) + 1e-2
        )
        top_weights = F.softmax(top_rews_normalized / temperature, dim=0)
    weights[top_indices] = top_weights

    return weights, nonfinite_mask, rews


# Compiled version (torch.compile requires PyTorch 2.0+)
if hasattr(torch, "compile"):
    _compute_weights_compiled = torch.compile(_compute_weights_impl)
else:
    _compute_weights_compiled = _compute_weights_impl


def make_optimize_once_fn(
    rollout,
):
    def optimize_once(
        config: Config,
        env,
        ctrls: torch.Tensor,
        ref_slice: tuple[torch.Tensor, ...],
        env_params: list[dict] = [{}],
        sample_params: dict | None = None,
    ) -> torch.Tensor:
        """Single step optimization of the policy parameters using DIAL MPC, no annealing is involved

        Args:
            config: Config
            graph: Warp graph
            model_wp: Warp model
            data_wp: Warp data
            ctrls: Control actions, shape (horizon_steps, num_actions)

        Returns:
            Control actions, shape (horizon_steps, num_actions)
        """
        ctrls = _sanitize_ctrls(config, ctrls)

        # sample ctrls
        ctrls_samples = sample_ctrls(
            config, ctrls, sample_params
        )  # (num_samples, horizon_steps, num_actions)

        # rollout
        # domain randomization: pick the minimum reward across all DR parameter sets
        min_rew = torch.full((config.num_samples,), float("inf"), device=config.device)
        for env_param in env_params:
            ctrls_samples, rews, terminate, rollout_info = rollout(
                config,
                env,
                ctrls_samples,
                ref_slice,
                env_param,
            )
            min_rew = torch.minimum(min_rew, rews)
        # Use worst-case rewards across DR parameter sets
        rews = min_rew

        # resample based on terminate condition

        # Compute weights using compiled or non-compiled version
        if config.use_torch_compile:
            weights, nonfinite_rew_mask, rews = _compute_weights_compiled(
                rews, config.num_samples, config.temperature
            )
        else:
            weights, nonfinite_rew_mask, rews = _compute_weights_impl(
                rews, config.num_samples, config.temperature
            )

        if nonfinite_rew_mask.any():
            loguru.logger.debug(
                "Sanitized non-finite optimizer rewards: "
                f"{nonfinite_rew_mask.sum()}/{config.num_samples}"
            )

        if nonfinite_rew_mask.all():
            ctrls_mean = ctrls
        else:
            ctrls_mean = (weights[:, None, None] * ctrls_samples).sum(dim=0)
        ctrls_mean = _sanitize_ctrls(config, ctrls_mean)

        # down sample traces by selecting topk and uniform samples for visualization
        n_uni = max(0, min(config.num_trace_uniform_samples, config.num_samples))
        n_topk = max(0, min(config.num_trace_topk_samples, config.num_samples))
        idx_uni = (
            torch.linspace(
                0,
                config.num_samples - 1,
                steps=n_uni,
                dtype=torch.long,
                device=config.device,
            )
            if n_uni > 0
            else torch.tensor([], dtype=torch.long, device=config.device)
        )
        idx_top = (
            torch.topk(rews, k=n_topk, largest=True).indices
            if n_topk > 0
            else torch.tensor([], dtype=torch.long, device=config.device)
        )
        sel_idx = torch.cat([idx_uni, idx_top], dim=0).long()

        # compute info
        info = {}
        for k, v in rollout_info.items():
            if k not in ["trace", "trace_sample"]:
                if isinstance(v, torch.Tensor):
                    v = v.cpu().numpy()
                if v.ndim == 1:
                    k_max = k + "_max"
                    k_min = k + "_min"
                    k_median = k + "_median"
                    k_mean = k + "_mean"
                    info[k_max] = v.max()
                    info[k_min] = v.min()
                    info[k_median] = np.median(v)
                    info[k_mean] = v.mean()
        # log reward
        rews_np = rews.detach().cpu().numpy()
        improvement = rews_np.max() - rews_np[0]
        info["improvement"] = improvement
        info["rew_max"] = rews_np.max()
        info["rew_min"] = rews_np.min()
        info["rew_median"] = np.median(rews_np)
        info["rew_mean"] = rews_np.mean()
        info["nonfinite_rew_frac"] = (
            nonfinite_rew_mask.to(torch.float32).mean().detach().cpu().numpy()
        )

        # Downsample and store trace site positions for selected sample trajectories
        if "trace" in rollout_info:
            info["trace_sample"] = (
                rollout_info["trace"][sel_idx].cpu().numpy()
            )  # (M, H, n_trace, 3)
            info["trace_cost"] = -rews[sel_idx].cpu().numpy()

        return ctrls_mean, terminate, info

    return optimize_once


def make_optimize_fn(
    optimize_once,
):
    def optimize(
        config: Config,
        env,
        ctrls: torch.Tensor,
        ref_slice: tuple[torch.Tensor, ...],
    ):
        """Full optimization loop at certain time step. Mainly involves simulation parameter annealing and sampling parameter annealing"""
        infos = []

        # schedule sampling parameters
        sample_params_list = []
        for i in range(config.max_num_iterations):
            sample_params = {
                "global_noise_scale": config.beta_traj**i,
            }
            sample_params_list.append(sample_params)

        # optimize
        improvement_history = []
        for i in range(config.max_num_iterations):
            ctrls, terminate, info = optimize_once(
                config,
                env,
                ctrls,
                ref_slice,
                config.env_params_list[i],
                sample_params_list[i],
            )
            infos.append(info)
            improvement_history.append(info["improvement"])

            # early stopping: check if last n steps all have improvement below threshold
            terminate_all = terminate.all()
            terminate_early_stopping = terminate_all and config.terminate_resample
            if (
                len(improvement_history) >= config.improvement_check_steps
                and not terminate_early_stopping
            ):
                recent_improvements = improvement_history[
                    -config.improvement_check_steps :
                ]
                if all(
                    imp < config.improvement_threshold for imp in recent_improvements
                ):
                    break

        # TODO: think about a better logic
        # append zeros to infos to make sure the length is the same as max_num_iterations
        fake_info = {}
        for k, v in infos[0].items():
            fake_info[k] = np.zeros_like(v)
        for _ in range(config.max_num_iterations - len(infos)):
            infos.append(fake_info)
        info_aggregated = {}
        for k in infos[0].keys():
            info_aggregated[k] = np.stack([info[k] for info in infos], axis=0)
        info_aggregated["opt_steps"] = np.array([i + 1])
        return ctrls, info_aggregated

    return optimize
