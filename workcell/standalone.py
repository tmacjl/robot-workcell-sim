"""Run one camera-guided pick in MuJoCo without ROS or an external planner."""
import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from cpu_replay import encoder_command, one_x_frames
from cpu_scenes import arrange
from cpu_vision import BACKEND, CpuVision
from layout import ROOT, SIDES
from motion import expert_actions
from render import Camera, font
from rgbd_probe import CAMERA, HEIGHT, WIDTH, rigid_transform
from sim_camera import SimRgbdCamera
from simulate import Workcell


@dataclass(frozen=True)
class CameraFrame:
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: dict


def observe(camera, cell, estimator, output):
    rgb, depth, meta = camera.capture(cell.d)
    k = np.asarray(meta["K"])
    intrinsics = dict(fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2],
                      meters_per_unit=meta["depth_scale_m"], max_depth_m=meta["max_valid_depth_m"])
    frame = CameraFrame(rgb, depth, intrinsics)
    return estimator.infer(frame, meta["observation_id"], overlay=output)


def save_video(cell, out):
    """Re-render the logged poses at one second of video per simulation second."""
    poses, times = cell.frames, np.asarray(cell.clock)
    cam = Camera(cell.m, WIDTH, HEIGHT, software=True)
    label_font = font(21)
    try:
        with tempfile.TemporaryDirectory(dir=out.parent) as temp:
            pending = Path(temp) / out.name
            with subprocess.Popen(encoder_command(pending, 2 * WIDTH, HEIGHT + 44), stdin=subprocess.PIPE) as writer:
                for i in one_x_frames(times, cover_end=True):
                    image = Image.new("RGB", (2 * WIDTH, HEIGHT + 44), "#183537")
                    image.paste(cam.shot(poses[i], "overview"), (0, 44))
                    image.paste(cam.shot(poses[i], CAMERA), (WIDTH, 44))
                    title = ImageDraw.Draw(image)
                    title.text((16, 7), f"MuJoCo   {times[i]-times[0]:05.2f} s   |   {cell.events[i]}",
                               font=label_font, fill="#ffffff")
                    title.text((WIDTH+16, 7), "Workcell RGB   |   1x", font=label_font, fill="#ffffff")
                    writer.stdin.write(image.tobytes())
                writer.stdin.close()
                if writer.wait():
                    raise RuntimeError("Replay encoder failed")
            pending.replace(out)
    finally:
        cam.close()


def run(out, seed, video):
    out.mkdir(parents=True, exist_ok=False)
    cell = Workcell()
    cell.reset(seed=seed, jitter=0)
    cell.m.vis.quality.offsamples = 0
    cell.m.vis.quality.shadowsize = 256
    rng = np.random.default_rng(seed)
    x = -0.155 + rng.uniform(-0.015, 0.015)
    y = -0.135 + rng.uniform(-0.015, 0.015)
    arrange(cell, {"cardboard_box": (x, y, rng.uniform(-0.10, 0.10))})
    cell.record = True
    cell.hold(0.18)
    station = json.loads((ROOT / "cpu_assets/pick-calibration.json").read_text())
    rest = mj.MjData(cell.m)
    mj.mj_forward(cell.m, rest)
    home = {s: rigid_transform(rest.site(s+"_tcp").xmat, rest.site(s+"_tcp").xpos) for s in SIDES}
    cid = cell.m.camera(CAMERA).id
    optical = rigid_transform(rest.cam_xmat[cid].reshape(3, 3) @ np.diag([1, -1, -1]), rest.cam_xpos[cid])
    estimator = CpuVision(station["vision_surface"], station["routes"], optical, home,
                          ROOT / "cpu_assets/reference_features.npz")
    report = dict(scene="single_box", seed=seed, backend=BACKEND, device="cpu", expected_bin="L1")
    with SimRgbdCamera(cell.m, software=True) as camera:
        before = observe(camera, cell, estimator, out / "before.png")
        report["before"] = before
        candidates = sorted(
            ((item["class_id"], g) for item in before["objects"] for g in item["grasps"]),
            key=lambda entry: entry[1]["score"], reverse=True,
        )
        rejected = []
        for label, grasp in candidates:
            side = station["routes"][label][0]
            world = optical @ np.asarray(grasp["T_camera_grasp"])
            # Candidate axes are approach, closing and lateral. The tool closes along X and approaches along Z.
            try:
                commands = expert_actions(cell.ik, label, world[:3, 3], cell.home[side],
                                          grasp_rotation=world[:3, [1, 2, 0]])
            except ValueError as exc:
                rejected.append(str(exc))
                continue
            report["selected"] = dict(class_id=label, candidate_id=grasp["candidate_id"],
                                      width_m=grasp["width_m"], T_world_grasp=world.tolist())
            report["outcome"] = cell.execute_actions(label, commands)
            break
        report["rejected_paths"] = rejected
        cell.hold(0.2)
        after = observe(camera, cell, estimator, out / "after.png")
        report["after"] = after
    outcome = report.get("outcome", {})
    report["passed"] = (outcome.get("success") is True and outcome.get("item") == "cardboard_box"
                        and outcome.get("bin") == report["expected_bin"] and not after["objects"])
    (out / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    if video:
        save_video(cell, out / "replay.mp4")
    print(f"Single-box pick: {outcome.get('item', 'no pick')} -> {outcome.get('bin', 'no bin')}; "
          f"passed={report['passed']}. Results: {out}", flush=True)
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path,
                        default=ROOT.parent / "runs" / datetime.now().strftime("demo-%Y%m%d-%H%M%S-%f"))
    parser.add_argument("--no-video", action="store_true")
    opts = parser.parse_args()
    raise SystemExit(0 if run(opts.out.expanduser().resolve(), opts.seed, not opts.no_video) else 1)
