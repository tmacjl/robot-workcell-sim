"""Generate the phase-II software's calibration files in a separate simulation directory."""
import argparse
import json
from pathlib import Path
import re
import shutil

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from garbage_sorting.control.tcp_cycle import FRAME, select_place
from garbage_sorting.coordination.config import load_batch_settings, load_taxonomy
from layout import BIN_RIM_Z, ITEMS, SIDES, TABLE_Z, bin_center
from phase2_camera import SERIAL
from rgbd_probe import CAMERA, rigid_transform
from simulate import Workcell


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def pose(matrix):
    return [*matrix[:3, 3].tolist(), *Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz").tolist()]


def point(cell, side, kind, q, frames, robot):
    data = mj.MjData(cell.m)
    data.qpos[cell.ik.q[side]] = q
    mj.mj_forward(cell.m, data)
    tcp = data.site(side + "_tcp")
    return dict(schema=f"garbage_sorting.tcp_{kind}.v1", arm={"L": "left", "R": "right"}[side],
                coordinate_frame=FRAME, robot_ip=robot, tool_argument="", wobj_argument="",
                coordinate_configuration=frames, joint_configuration_recorded=True,
                robot_joint_rad=q.tolist(), robot_joint_degrees=np.rad2deg(q).tolist(),
                tcp_pose_m_rad=pose(rigid_transform(tcp.xmat, tcp.xpos)), source="MuJoCo forward kinematics")


def generate(repo, root, *, cpu_gripper=False):
    repo, root = repo.resolve(), root.resolve()
    if root.exists():
        raise FileExistsError(f"Choose a new directory for the simulation profile: {root}")
    configs = repo / "configs"
    taxonomy = load_taxonomy(configs / "inference/dual_arm_classes.example.json")
    if {r["id"] for r in taxonomy} != set(ITEMS):
        raise ValueError("Workcell and delivery taxonomy differ")
    cell = Workcell()
    mj.mj_forward(cell.m, cell.d)
    camera = cell.m.camera(CAMERA).id
    optical = rigid_transform(cell.d.cam_xmat[camera].reshape(3, 3) @ np.diag([1, -1, -1]),
                              cell.d.cam_xpos[camera])
    calibration = root / "configs/calibration"
    root.mkdir(parents=True, exist_ok=False)
    try:
        calibration.mkdir(parents=True)
        planning, inference = root / "configs/planning", root / "configs/inference"
        planning.mkdir()
        shutil.copytree(configs / "inference", inference)
        shutil.copytree(configs / "ros2", root / "configs/ros2")
        # Only dependency directories are shared with the authorised checkout; run logs stay in this profile.
        for name in ("src", "third_party"):
            (root / name).symlink_to(repo / name, target_is_directory=True)
        (root / "runtime").mkdir()
        for name in ("envs", "models", "anygrasp"):
            (root / "runtime" / name).symlink_to(repo / "runtime" / name, target_is_directory=True)
        routes = {}
        pad_bounds = []
        for side, arm in zip(SIDES, ("left", "right")):
            raw = json.loads((configs / "planning" / f"{arm}_arm.tcp_cycle.example.json").read_text())
            robot = f"{arm}-mujoco.invalid"
            raw.update(robot_ip=robot, tcp_geometry_confirmed=True, gripper_travel_confirmed=True,
                       path_commissioned=False)
            if cpu_gripper:
                # Both MJCF grippers slide along their local TCP X. The upstream example
                # for the right physical tool uses a different frame convention.
                site = cell.d.site(side + "_tcp")
                local = site.xmat.reshape(3,3).T
                pads = [cell.d.geom(side+p+"_pad") for p in ("_neg", "_pos")]
                centres = np.array([local @ (p.xpos-site.xpos) for p in pads])
                axis = centres[1]-centres[0]
                np.testing.assert_allclose(axis/np.linalg.norm(axis), [1.,0.,0.], atol=1e-6)
                raw["tcp_axes"] = dict(approach="+z", closing="+x")
                for pad, centre in zip(pads, centres):
                    extents = np.abs(local @ pad.xmat.reshape(3,3)) @ cell.m.geom_size[pad.id]
                    pad_bounds.append(np.abs(centre)+extents)
            raw["gripper"]["port"] = f"/dev/NO_PHYSICAL_GRIPPER_{side}"
            raw["pick_plane"]["equation_wobj_m"] = [0., 0., 1., -TABLE_Z]
            raw["pick_plane"]["source"] = "MuJoCo table, simulated work object equals world"
            # The base links are wall-mounted. The planner requires an upright work-object Z axis.
            base, flange, tcp = (cell.d.body(side + "_base"), cell.d.body(side + "_link_6"),
                                 cell.d.site(side + "_tcp"))
            world_base = rigid_transform(base.xmat, base.xpos)
            flange_tcp = np.linalg.solve(rigid_transform(flange.xmat, flange.xpos),
                                         rigid_transform(tcp.xmat, tcp.xpos))
            frames = dict(base_m_rad=[0.]*6, wobj_m_rad=pose(np.linalg.inv(world_base)),
                          tool_m_rad=pose(flange_tcp))
            prefix = calibration / (arm + "_arm")
            save(prefix.with_suffix(".camera.json"),
                 dict(arm=arm, robot_ip=robot, camera_serial=SERIAL, translation_unit="m",
                      frame_configuration=frames, T_wobj_camera=optical.tolist(),
                      source="MuJoCo calibrated optical frame in simulated world"))
            save(prefix.with_suffix(".home.local.json"),
                 point(cell, side, "home", cell.home[side], frames, robot))
            for index in (1, 2, 3):
                q = cell.ik.near(side, (*bin_center(side, index), BIN_RIM_Z + .075), cell.home[side])
                place = point(cell, side, "place", q, frames, robot)
                save(prefix.with_suffix(f".place_{index}.local.json"), place)
                if index == 1:
                    save(prefix.with_suffix(".place.local.json"), place)
            sam = inference / f"sam3.{arm}-three-waste"
            shutil.copyfile(str(sam) + ".example.json", str(sam) + ".local.json")
            cfg_file = planning / f"{arm}_arm.tcp_cycle.local.json"
            save(cfg_file, raw)
            cfg = load_batch_settings(cfg_file, arm)
            for row in taxonomy:
                if row["arm"] == arm:
                    key = row["id"]
                    idx = int(re.fullmatch(rf"{arm}_arm\.place_([123])\.local\.json",
                                          Path(raw["place_files_by_class"][key]).name).group(1))
                    target = select_place(cfg, key)["tcp_pose_m_rad"]
                    np.testing.assert_allclose(target[:2], bin_center(side, idx), atol=.001, rtol=0)
                    if ITEMS[key][1:3] != (side, idx):
                        raise ValueError(f"Bin routing differs for {key}")
                    routes[key] = side + str(idx)
        table = cell.d.geom("table_top").xpos
        half = cell.m.geom("table_top").size
        border = .015
        surface = dict(z=float(table[2]+half[2]), bounds=[
            float(table[0]-half[0]+border), float(table[0]+half[0]-border),
            float(table[1]-half[1]+border), float(table[1]+half[1]-border)])
        if pad_bounds:
            surface["open_pad_bounds_tcp_m"] = np.max(pad_bounds, axis=0).tolist()
        save(root / "simulation.json", dict(simulation_only=True, camera_serial=SERIAL,
                                            work_object="MuJoCo world", routes=routes, vision_surface=surface))
        return routes
    except BaseException:
        shutil.rmtree(root)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("new_profile", type=Path)
    opts = parser.parse_args()
    print(json.dumps(generate(opts.checkout, opts.new_profile), indent=2))
