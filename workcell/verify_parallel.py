"""Reintegrate recorded actuator commands and independently score each physical run."""
import argparse
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from layout import BIN_RIM_Z, CONTROL_DT, ITEMS, bin_center
from simulate import Workcell


FINAL_TICKS = 10
MAX_STATE_ERROR = 1e-7
ROBOT_TYPES = {2, 4}


def settled_in_destination(cell, key, geom):
    _, side, index, shape, (sx, sy), height, _, _ = ITEMS[key]
    position = cell.d.body(key).xpos
    rotation = cell.d.geom_xmat[geom].reshape(3, 3)
    if shape == "cylinder":
        extent = sx * np.linalg.norm(rotation[:, :2], axis=1) + height * np.abs(rotation[:, 2])
    else:
        extent = np.abs(rotation) @ [sx, sy, height]

    center = bin_center(side, index)
    within_walls = np.all(np.abs(position[:2] - center) + extent[:2] < [0.14, 0.12])
    below_rim = position[2] + extent[2] < BIN_RIM_Z
    speed = np.linalg.norm(cell.d.joint(key + "_free").qvel[:3])
    floor = cell.m.geom(f"{side}{index}_floor").id
    return within_walls and below_rim and speed < 0.04 and cell.resting_support(geom, floor)


def verify(directory):
    with np.load(directory / "controls.npz", allow_pickle=False) as record:
        initial, controls = record["initial_state"], record["controls"]
    with np.load(directory / "replay.npz", allow_pickle=False) as replay:
        poses, times = replay["qpos"], replay["time"]
        items, stages = replay["item"], replay["stage"]

    cell = Workcell()
    model, data = cell.m, cell.d
    frames = len(controls) + 1
    state_type = mj.mjtState.mjSTATE_INTEGRATION
    if (len(controls) < FINAL_TICKS or initial.shape != (mj.mj_stateSize(model, state_type),)
            or controls.shape != (frames - 1, model.nu) or poses.shape != (frames, model.nq)
            or times.shape != (frames,) or items.shape != (frames, 2) or stages.shape != items.shape):
        raise ValueError("Recorded state, control or annotation dimensions differ from the workcell")
    if (not all(np.isfinite(a).all() for a in (initial, controls, poses, times))
            or not np.allclose(np.diff(times), CONTROL_DT)):
        raise ValueError("Non-finite values or inconsistent control timestamps")

    mj.mj_setState(model, data, initial, state_type)
    mj.mj_forward(model, data)
    error = float(np.max(np.abs(data.qpos - poses[0])))
    unexpected = Counter()
    geom_ids = {key: model.geom(key + "_solid").id for key in ITEMS}
    stable = Counter()
    substeps = round(CONTROL_DT / model.opt.timestep)

    for i, target in enumerate(controls, start=1):
        data.ctrl[:] = target
        allowed_pads = {}
        carried = set()
        for column, side in enumerate(("L", "R")):
            key = str(items[i, column])
            if key:
                geom = geom_ids[key]
                allowed_pads.update({pad: geom for pad in cell.pad[side]})
                if stages[i, column] in ("place", "settle_wrist"):
                    carried.add(geom)
        for _ in range(substeps):
            mj.mj_step(model, data)
            for (a, b), separation in zip(data.contact.geom, data.contact.dist):
                if separation >= 0 or allowed_pads.get(a) == b or allowed_pads.get(b) == a:
                    continue
                if cell.types[a] in ROBOT_TYPES or cell.types[b] in ROBOT_TYPES or a in carried or b in carried:
                    pair = tuple(sorted((cell.geoms[a], cell.geoms[b])))
                    unexpected[pair] += 1

        error = max(error, float(np.max(np.abs(data.qpos - poses[i]))))
        if i >= frames - FINAL_TICKS:
            for key, geom in geom_ids.items():
                if settled_in_destination(cell, key, geom):
                    stable[key] += 1

    passed = sum(stable[key] == FINAL_TICKS for key in ITEMS)
    print(f"{times[-1] - times[0]:.2f} simulation seconds, {passed}/{len(ITEMS)} settled in correct bins")
    print(f"Unexpected contacts {dict(unexpected)}")
    print(f"Maximum qpos difference from recorded physics {error:.3g}")
    return passed == len(ITEMS) and not unexpected and error < MAX_STATE_ERROR


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    raise SystemExit(0 if verify(parser.parse_args().directory) else 1)
