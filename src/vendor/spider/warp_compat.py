# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib
import warnings

import warp as wp

_SHIM_APPLIED = False
_solver_math = None
_solver_types = None
_eval = None
_eval_init = None
_eval_pt = None
_in_bracket = None
_rescale = None


def _build_solver_kernel_patches():
    @wp.kernel
    def linesearch_iterative_compat(
        # Model:
        nv: int,
        opt_tolerance: wp.array(dtype=float),
        opt_ls_tolerance: wp.array(dtype=float),
        opt_ls_iterations: int,
        opt_impratio_invsqrt: wp.array(dtype=float),
        stat_meaninertia: float,
        # Data in:
        ne_in: wp.array(dtype=int),
        nf_in: wp.array(dtype=int),
        nefc_in: wp.array(dtype=int),
        contact_friction_in: wp.array(dtype=_solver_types.vec5),
        contact_efc_address_in: wp.array2d(dtype=int),
        efc_type_in: wp.array2d(dtype=int),
        efc_id_in: wp.array2d(dtype=int),
        efc_D_in: wp.array2d(dtype=float),
        efc_frictionloss_in: wp.array2d(dtype=float),
        efc_Jaref_in: wp.array2d(dtype=float),
        efc_search_dot_in: wp.array(dtype=float),
        efc_jv_in: wp.array2d(dtype=float),
        efc_quad_in: wp.array2d(dtype=wp.vec3),
        efc_quad_gauss_in: wp.array(dtype=wp.vec3),
        efc_done_in: wp.array(dtype=bool),
        njmax_in: int,
        # Data out:
        efc_alpha_out: wp.array(dtype=float),
    ):
        worldid = wp.tid()

        if efc_done_in[worldid]:
            return

        impratio_invsqrt = opt_impratio_invsqrt[worldid % opt_impratio_invsqrt.shape[0]]
        efc_type = efc_type_in[worldid]
        efc_id = efc_id_in[worldid]
        efc_D = efc_D_in[worldid]
        efc_frictionloss = efc_frictionloss_in[worldid]
        efc_Jaref = efc_Jaref_in[worldid]
        efc_jv = efc_jv_in[worldid]
        efc_quad = efc_quad_in[worldid]
        efc_quad_gauss = efc_quad_gauss_in[worldid]
        tolerance = opt_tolerance[worldid % opt_tolerance.shape[0]]
        ls_tolerance = opt_ls_tolerance[worldid % opt_ls_tolerance.shape[0]]
        ne_clip = min(njmax_in, ne_in[worldid])
        nef_clip = min(njmax_in, ne_clip + nf_in[worldid])
        nefc_clip = min(njmax_in, nefc_in[worldid])

        # Warp 1.13 removed wp.math.sqrt. Use wp.sqrt directly instead.
        snorm = wp.sqrt(efc_search_dot_in[worldid])
        scale = stat_meaninertia * wp.float(wp.max(1, nv))
        gtol = tolerance * ls_tolerance * snorm * scale
        p0 = wp.vec3(efc_quad_gauss[0], efc_quad_gauss[1], 2.0 * efc_quad_gauss[2])
        p0 += _eval_init(
            contact_friction_in,
            contact_efc_address_in,
            ne_clip,
            nef_clip,
            nefc_clip,
            impratio_invsqrt,
            efc_type,
            efc_id,
            efc_D,
            efc_frictionloss,
            efc_Jaref,
            efc_jv,
            efc_quad,
            0.0,
        )

        lo_alpha_in = -_solver_math.safe_div(p0[1], p0[2])
        lo_in = _eval_pt(efc_quad_gauss, lo_alpha_in)
        lo_in += _eval_init(
            contact_friction_in,
            contact_efc_address_in,
            ne_clip,
            nef_clip,
            nefc_clip,
            impratio_invsqrt,
            efc_type,
            efc_id,
            efc_D,
            efc_frictionloss,
            efc_Jaref,
            efc_jv,
            efc_quad,
            lo_alpha_in,
        )

        lo_less = lo_in[1] < p0[1]
        lo = wp.where(lo_less, lo_in, p0)
        lo_alpha = wp.where(lo_less, lo_alpha_in, 0.0)
        hi = wp.where(lo_less, p0, lo_in)
        hi_alpha = wp.where(lo_less, 0.0, lo_alpha_in)

        alpha = float(0.0)
        for _ in range(opt_ls_iterations):
            lo_next_alpha = lo_alpha - _solver_math.safe_div(lo[1], lo[2])
            hi_next_alpha = hi_alpha - _solver_math.safe_div(hi[1], hi[2])
            mid_alpha = 0.5 * (lo_alpha + hi_alpha)

            lo_next, hi_next, mid = _eval(
                contact_friction_in,
                contact_efc_address_in,
                ne_clip,
                nef_clip,
                nefc_clip,
                impratio_invsqrt,
                efc_type,
                efc_id,
                efc_D,
                efc_frictionloss,
                efc_Jaref,
                efc_jv,
                efc_quad,
                lo_next_alpha,
                hi_next_alpha,
                mid_alpha,
            )
            lo_next += _eval_pt(efc_quad_gauss, lo_next_alpha)
            hi_next += _eval_pt(efc_quad_gauss, hi_next_alpha)
            mid += _eval_pt(efc_quad_gauss, mid_alpha)

            swap_lo_lo_next = _in_bracket(lo, lo_next)
            lo = wp.where(swap_lo_lo_next, lo_next, lo)
            lo_alpha = wp.where(swap_lo_lo_next, lo_next_alpha, lo_alpha)
            swap_lo_mid = _in_bracket(lo, mid)
            lo = wp.where(swap_lo_mid, mid, lo)
            lo_alpha = wp.where(swap_lo_mid, mid_alpha, lo_alpha)
            swap_lo_hi_next = _in_bracket(lo, hi_next)
            lo = wp.where(swap_lo_hi_next, hi_next, lo)
            lo_alpha = wp.where(swap_lo_hi_next, hi_next_alpha, lo_alpha)
            swap_lo = swap_lo_lo_next or swap_lo_mid or swap_lo_hi_next

            swap_hi_hi_next = _in_bracket(hi, hi_next)
            hi = wp.where(swap_hi_hi_next, hi_next, hi)
            hi_alpha = wp.where(swap_hi_hi_next, hi_next_alpha, hi_alpha)
            swap_hi_mid = _in_bracket(hi, mid)
            hi = wp.where(swap_hi_mid, mid, hi)
            hi_alpha = wp.where(swap_hi_mid, mid_alpha, hi_alpha)
            swap_hi_lo_next = _in_bracket(hi, lo_next)
            hi = wp.where(swap_hi_lo_next, lo_next, hi)
            hi_alpha = wp.where(swap_hi_lo_next, lo_next_alpha, hi_alpha)
            swap_hi = swap_hi_hi_next or swap_hi_mid or swap_hi_lo_next

            ls_done = (
                (not swap_lo and not swap_hi)
                or (lo[1] < 0 and lo[1] > -gtol)
                or (hi[1] > 0 and hi[1] < gtol)
            )

            improved = lo[0] < p0[0] or hi[0] < p0[0]
            lo_better = lo[0] < hi[0]
            alpha = wp.where(improved and lo_better, lo_alpha, alpha)
            alpha = wp.where(improved and not lo_better, hi_alpha, alpha)
            if ls_done:
                break

        efc_alpha_out[worldid] = alpha

    @wp.kernel
    def solve_done_compat(
        # Model:
        nv: int,
        opt_tolerance: wp.array(dtype=float),
        opt_iterations: int,
        stat_meaninertia: float,
        # Data in:
        efc_grad_dot_in: wp.array(dtype=float),
        efc_cost_in: wp.array(dtype=float),
        efc_prev_cost_in: wp.array(dtype=float),
        efc_done_in: wp.array(dtype=bool),
        # Data out:
        solver_niter_out: wp.array(dtype=int),
        efc_done_out: wp.array(dtype=bool),
        nsolving_out: wp.array(dtype=int),
    ):
        worldid = wp.tid()

        if efc_done_in[worldid]:
            return

        solver_niter_out[worldid] += 1
        tolerance = opt_tolerance[worldid % opt_tolerance.shape[0]]

        improvement = _rescale(
            nv,
            stat_meaninertia,
            efc_prev_cost_in[worldid] - efc_cost_in[worldid],
        )
        gradient = _rescale(
            nv,
            stat_meaninertia,
            wp.sqrt(efc_grad_dot_in[worldid]),
        )
        done = (improvement < tolerance) or (gradient < tolerance)
        if done or solver_niter_out[worldid] == opt_iterations:
            efc_done_out[worldid] = True
            wp.atomic_add(nsolving_out, 0, -1)

    return linesearch_iterative_compat, solve_done_compat


def _patch_solver_kernels() -> bool:
    global _solver_math
    global _solver_types
    global _eval
    global _eval_init
    global _eval_pt
    global _in_bracket
    global _rescale

    try:
        solver = importlib.import_module("mujoco_warp._src.solver")
    except ModuleNotFoundError:
        return False

    if getattr(solver, "_spider_warp_compat_patched", False):
        return True

    _solver_math = solver.math
    _solver_types = solver.types
    _eval = solver._eval
    _eval_init = solver._eval_init
    _eval_pt = solver._eval_pt
    _in_bracket = solver._in_bracket
    _rescale = solver._rescale

    linesearch_iterative_compat, solve_done_compat = _build_solver_kernel_patches()
    solver.linesearch_iterative = linesearch_iterative_compat
    solver.solve_done = solve_done_compat
    solver._spider_warp_compat_patched = True
    return True


def ensure_mujoco_warp_compat() -> None:
    """Patch Warp namespace changes that break the pinned mujoco_warp revision."""

    global _SHIM_APPLIED

    math_namespace = getattr(wp, "math", None)
    if math_namespace is None or hasattr(math_namespace, "sqrt"):
        return
    if not hasattr(wp, "sqrt"):
        return

    math_namespace.sqrt = wp.sqrt
    patched_solver = _patch_solver_kernels()

    if _SHIM_APPLIED:
        return

    warnings.warn(
        (
            "Applied Warp compatibility shim for mujoco_warp: "
            "`wp.math.sqrt` -> `wp.sqrt`"
            + (
                " and patched mujoco_warp solver kernels."
                if patched_solver
                else "."
            )
        ),
        RuntimeWarning,
        stacklevel=2,
    )
    _SHIM_APPLIED = True
