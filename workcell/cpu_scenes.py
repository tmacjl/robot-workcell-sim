"""Simulator fixtures for placing, recording and scoring scenes. The perception worker never imports this file."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from cpu_fixture_model import TRAY_START, TRAY_TOP_M
from layout import ITEMS, TABLE_Z
from phase2_camera import to_dataset_frame
from sim_camera import SimRgbdCamera
from simulate import Workcell


@dataclass(frozen=True)
class Placement:
    x_m: float
    y_m: float
    yaw_rad: float = 0.
    pitch_rad: float = 0.
    support_above_table_m: float = 0.
    initial_y_speed_m_s: float = 0.


def challenge_scenes():
    # The same sorting policy and referee are used for every fixture.
    side = math.pi/2
    return {
        "moving_tray": {"beverage_can":Placement(*TRAY_START,support_above_table_m=TRAY_TOP_M)},
        "jaw_clearance": {"cardboard_box":Placement(-.135,-.150,side),
                          "beverage_can":Placement(-.055,-.150),
                          "other_plastic":Placement(-.216,-.150)},
        "lying_pair": {"plastic_bottle":Placement(-.143,-.152,.55,side),
                       "beverage_can":Placement(.143,-.194,-.60,side)},
        "tight_gap": {"cardboard_box":Placement(-.154,-.120),
                      "waste_glass":Placement(-.082,-.116),
                      "beverage_can":Placement(.145,-.218,-.26)},
        "stacked": {"cardboard_box":Placement(-.13,-.13,.16),
                    "fabric":Placement(-.113,-.124,-.28,support_above_table_m=.058),
                    "beverage_can":Placement(.152,-.222,.33)},
        "rolling_can": {"beverage_can":Placement(.14,.026,0.,side,initial_y_speed_m_s=-.047)},
    }


def arrange(cell, placements):
    challenge = any(isinstance(p, Placement) for p in placements.values())
    for i, (key, spec) in enumerate(ITEMS.items()):
        joint = cell.d.joint(key+"_free")
        entry = placements.get(key)
        if isinstance(entry, Placement):
            rot = Rotation.from_euler("ZY", [entry.yaw_rad, entry.pitch_rad])
            solid = cell.m.geom(key+"_solid")
            up = rot.as_matrix()[2]
            if solid.type[0] == mj.mjtGeom.mjGEOM_CYLINDER:
                height = solid.size[0]*np.linalg.norm(up[:2]) + solid.size[1]*abs(up[2])
            else:
                height = np.abs(up) @ solid.size
            joint.qpos[:3] = [entry.x_m, entry.y_m, TABLE_Z+entry.support_above_table_m+height+.002]
            joint.qpos[3:] = rot.as_quat(scalar_first=True)
        elif entry is not None:
            x, y, yaw = entry
            joint.qpos[:3] = [x, y, TABLE_Z+spec[5]+.002]
            joint.qpos[3:] = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
        else:
            joint.qpos[:3] = [3., -.7+.18*i, .15]
            joint.qpos[3:] = [1., 0., 0., 0.]
        joint.qvel[:] = 0.
    mj.mj_forward(cell.m, cell.d)
    if challenge:
        for contact in cell.d.contact:
            if contact.dist < -.0005 and any(cell.types[g]==8 for g in contact.geom):
                raise ValueError(f"Intersecting challenge fixtures: {[cell.geoms[g] for g in contact.geom]}")
    cell.hold(.6 if challenge else .26)
    for key, entry in placements.items():
        if isinstance(entry, Placement) and entry.initial_y_speed_m_s:
            # A can arriving on its side starts in rolling contact. Apply the initial
            # velocity once, before the first observation, then let MuJoCo evolve it.
            joint = cell.d.joint(key+"_free")
            radius = cell.m.geom(key+"_solid").size[0]
            omega_x = -entry.initial_y_speed_m_s/radius
            rotation = Rotation.from_quat(joint.qpos[3:], scalar_first=True)
            joint.qvel[:3] = [0., entry.initial_y_speed_m_s, 0.]
            joint.qvel[3:] = rotation.inv().apply([omega_x,0.,0.])


def calibrate(profile, out, shots=6):
    from cpu_vision import Segmenter, appearance, point_image

    surface = json.loads((profile/"simulation.json").read_text())["vision_surface"]
    seg = Segmenter()
    cell = Workcell()
    cell.reset(seed=41, jitter=0)
    cell.m.vis.quality.offsamples = 0
    diffuse = cell.m.light_diffuse.copy()
    rng = np.random.default_rng(41107)
    labels, features, positions = [], [], []
    with SimRgbdCamera(cell.m, software=True) as camera:
        arrange(cell, {})
        background = to_dataset_frame(*camera.capture(cell.d))
        world_camera = np.asarray(background.metadata["T_world_from_optical"])
        for key in ITEMS:
            count = 0
            for _ in range(shots):
                x, y = rng.uniform([-.22, -.30], [.22, .14])
                yaw = rng.uniform(-math.pi, math.pi)
                cell.m.light_diffuse[:] = diffuse*rng.uniform(.83, 1.13)
                arrange(cell, {key:(x, y, yaw)})
                frame = to_dataset_frame(*camera.capture(cell.d))
                xyz = point_image(frame, world_camera)
                masks = seg.masks(frame.rgb, xyz, surface, frame.depth, background.depth)
                if len(masks) != 1:
                    raise RuntimeError(f"Expected a single calibration instance for {key}, got {len(masks)}")
                mask, _ = masks[0]
                features.append(appearance(frame.rgb[mask], xyz[mask], surface["z"]))
                labels.append(key)
                positions.append([x, y, yaw])
                count += 1
            print(f"{key}: {count} labelled camera observations", flush=True)
        renderer = camera.renderer.renderer_name
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, labels=np.array(labels), features=np.stack(features),
                        background_mm=background.depth, world_camera=world_camera,
                        camera_k=np.asarray(background.metadata["K"]))
    return dict(seed=41107, samples=len(labels), per_class=shots, renderer=renderer, device=seg.device,
                positions_world_yaw=positions)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    opts = ap.parse_args()
    report = calibrate(opts.profile, opts.out)
    opts.out.with_suffix(".json").write_text(json.dumps(report, indent=2)+"\n")
