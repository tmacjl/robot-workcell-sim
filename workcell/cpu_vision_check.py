"""Held-out RGB-D recognition and localisation trials on the eight simulated assets."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from cpu_scenes import arrange
from cpu_vision import CpuVision
from layout import ITEMS
from phase2_camera import to_dataset_frame
from sim_camera import SimRgbdCamera
from simulate import Workcell


def check(profile, refs):
    seed = 27031
    rng = np.random.default_rng(seed)
    model = CpuVision.from_profile(profile, refs)
    cell = Workcell()
    cell.reset(seed=138, jitter=0)
    cell.m.vis.quality.offsamples = 0
    lighting = cell.m.light_diffuse.copy()
    rows = []
    with SimRgbdCamera(cell.m, software=True) as camera:
        def observe(name, objects, exposure=1., unknown=False):
            cell.m.light_diffuse[:] = lighting*exposure
            arrange(cell, objects)
            frame = to_dataset_frame(*camera.capture(cell.d))
            answer = model.infer(frame, frame.metadata["observation_id"])
            expected = [] if unknown else sorted(objects)
            found = [o["class_id"] for o in answer["objects"]]
            centers = {}
            for obj in answer["objects"]:
                key = obj["class_id"]
                if key in objects and obj["grasps"]:
                    grasp = np.array(obj["grasps"][0]["T_camera_grasp"])
                    world = model.world_camera @ grasp
                    truth = cell.d.body(key).xpos
                    centers[key] = dict(estimated_xyz_m=world[:3, 3].tolist(),
                                        xy_error_mm=float(1000*np.linalg.norm(world[:2, 3]-truth[:2])))
            rows.append(dict(case=name, expected=expected, predicted=found, correct=(
                found == [None] if unknown else Counter(expected) == Counter(found)), centers=centers,
                total_s=answer["timings"]["perception_s"], sam_iou=[o["sam_depth_iou"] for o in answer["objects"]],
                distances=[[o["class_distance"],o["class_margin"]] for o in answer["objects"]]))

        observe("empty", {})
        for key in ITEMS:
            for i in range(3):
                x, y, yaw = rng.uniform([-.20, -.30, -2.7], [.20, .12, 2.7])
                observe(f"single_{key}_{i+1}", {key:(x, y, yaw)}, rng.uniform(.83, 1.13))
        observe("shift_a", {"cardboard_box":(-.16, -.10, .37)})
        observe("shift_b", {"cardboard_box":(-.06, -.10, .37)})
        observe("mixed_four", {"beverage_can":(-.155,-.20,.44), "plastic_bottle":(.15,.08,-.4),
                               "cardboard_box":(.16,-.21,.25), "fabric":(-.18,.09,-.35)})
        observe("mixed_eight", {k:(*v[-1], rng.uniform(-.6,.6)) for k,v in ITEMS.items()})
        ids = cell.m.geom_bodyid == cell.m.body("cardboard_box").id
        cell.m.geom_rgba[ids] = [1., .02, .94, 1.]
        observe("unseen_magenta_asset", {"cardboard_box":(-.07,-.1,.1)}, unknown=True)
        renderer = camera.renderer.renderer_name
    return dict(calibration_seed=41107, test_seed=seed, renderer=renderer, model_device=model.segmenter.device,
                expected_inputs="RGB, registered Z16, intrinsics, stationary workcell calibration",
                trials=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--refs", type=Path, default=Path(__file__).parent/"cpu_assets/reference_features.npz")
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    report = check(opts.profile, opts.refs)
    opts.out.write_text(json.dumps(report, indent=2)+"\n")
    print(sum(r["correct"] for r in report["trials"]), "/", len(report["trials"]), "scenes recognised")
