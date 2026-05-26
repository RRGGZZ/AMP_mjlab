# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Utils for mujoco.

Author: Chaoyi Pan
Date: 2025-11-01
"""

from contextlib import contextmanager
import re

import mujoco
import mujoco.viewer


AUX_GEOM_GROUP = 3
_AUX_GEOM_NAME_RE = re.compile(r"^(?:lf[0-3]|rf[0-3]|lh|rh)$")


def is_aux_collision_geom_name(name: str | None) -> bool:
    if not name:
        return False
    return bool(_AUX_GEOM_NAME_RE.fullmatch(name) or name.endswith("_collision"))


def hide_auxiliary_geoms(model: mujoco.MjModel) -> None:
    """Move helper collision/support geoms into a hidden visual group."""
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if is_aux_collision_geom_name(name):
            model.geom_group[gid] = AUX_GEOM_GROUP


def configure_visual_options(vopt: mujoco.MjvOption | None) -> None:
    if vopt is None:
        return
    vopt.geomgroup[AUX_GEOM_GROUP] = 0
    vopt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
    vopt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False


def get_viewer(show_viewer: bool, model: mujoco.MjModel, data: mujoco.MjData):
    if show_viewer:
        run_viewer = lambda: mujoco.viewer.launch_passive(model, data)
    else:
        cam = mujoco.MjvCamera()
        cam.type = 2
        cam.fixedcamid = 0

        @contextmanager
        def run_viewer():
            yield type(
                "DummyViewer",
                (),
                {"is_running": lambda: True, "sync": lambda: None, "cam": 0},
            )

    return run_viewer
