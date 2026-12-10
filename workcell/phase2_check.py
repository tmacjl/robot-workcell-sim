"""Check actual MuJoCo frames across two ROS 2 processes using the original decoder."""
import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from phase2_camera import OPTICAL_FRAME, SERIAL, TOPIC, message_for, to_dataset_frame


def digest(image):
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def receive(pipe):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from garbage_sorting_interfaces.msg import RGBDFrame
    from garbage_sorting.coordination.ros_nodes import configure_rgbd_transport, unpack_frame
    from garbage_sorting.inference.grasping.scene import from_rgbd

    configure_rgbd_transport()
    rclpy.init()
    node = rclpy.create_node("sim_phase2_check_receiver")
    seen = set()

    def on_frame(msg):
        if msg.camera_serial != SERIAL or msg.observation_id in seen:
            return
        frame = unpack_frame(msg)
        scene = from_rgbd(frame.rgb, frame.depth, **frame.intrinsics)
        u, v = scene.pixels_uv.T
        np.testing.assert_allclose(scene.points[:, 2], frame.depth[v, u] * msg.meters_per_unit,
                                   atol=1e-6, rtol=0)
        np.testing.assert_allclose(scene.colors, frame.rgb[v, u] / 255., atol=1e-6, rtol=0)
        assert scene.rgb_sha256 == digest(frame.rgb)
        seen.add(msg.observation_id)
        pipe.send(dict(id=msg.observation_id, stamp_ns=msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec,
                       rgb_sha256=scene.rgb_sha256, depth_sha256=digest(frame.depth),
                       frame=msg.header.frame_id, serial=msg.camera_serial, intrinsics=frame.intrinsics,
                       shape=list(frame.depth.shape), cloud_points=len(scene.points)))

    try:
        node.create_subscription(RGBDFrame, TOPIC, on_frame, qos_profile_sensor_data)
        pipe.send("ready")
        while not pipe.poll():
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def setup_scene(cell, contents):
    import mujoco
    from layout import ITEMS, TABLE_Z

    for i, (name, (_, _, _, _, _, half_height, _, _)) in enumerate(ITEMS.items()):
        joint = cell.d.joint(name + "_free")
        joint.qpos[:3] = ((*contents[name], TABLE_Z + half_height + .002)
                          if name in contents else (3., -.7 + .18*i, .15))
        joint.qpos[3:] = [1., 0., 0., 0.]
        joint.qvel[:] = 0
    mujoco.mj_forward(cell.m, cell.d)
    cell.hold(.16)


def run():
    import rclpy
    from garbage_sorting.coordination.ros_nodes import configure_rgbd_transport
    from garbage_sorting_interfaces.msg import RGBDFrame
    from rclpy.qos import qos_profile_sensor_data
    from sim_camera import SimRgbdCamera
    from simulate import Workcell

    cases = [
        ("empty", {}), ("cardboard", {"cardboard_box": (-.17, -.08)}),
        ("cardboard_plus_100mm_x", {"cardboard_box": (-.07, -.08)}),
        ("can", {"beverage_can": (.16, -.28)}),
        ("both", {"cardboard_box": (-.17, -.08), "beverage_can": (.16, -.28)}),
    ]
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=receive, args=(child,))
    worker.start()
    child.close()
    configure_rgbd_transport()
    rclpy.init()
    node = rclpy.create_node("sim_phase2_check_camera")
    results = []
    try:
        if not parent.poll(20) or parent.recv() != "ready":
            raise TimeoutError("The ROS receiver did not start")
        tx = node.create_publisher(RGBDFrame, TOPIC, qos_profile_sensor_data)
        deadline = time.monotonic() + 10
        while tx.get_subscription_count() == 0:
            if time.monotonic() > deadline:
                raise TimeoutError("DDS could not discover the receiver")
            time.sleep(.05)
        cell = Workcell()
        cell.reset(seed=42, jitter=0.)
        cell.m.vis.quality.offsamples = 0
        with SimRgbdCamera(cell.m) as camera:
            for name, contents in cases:
                setup_scene(cell, contents)
                stamp = node.get_clock().now()
                frame = to_dataset_frame(*camera.capture(cell.d))
                msg = message_for(frame, stamp.to_msg())
                tx.publish(msg)
                deadline = time.monotonic() + 10
                while not parent.poll(.3):
                    if not worker.is_alive() or time.monotonic() > deadline:
                        raise TimeoutError(f"DDS did not deliver {name}")
                    tx.publish(msg)
                receipt = parent.recv()
                valid = (frame.depth > 0) & (frame.depth * frame.intrinsics["meters_per_unit"] <
                                             frame.intrinsics["max_depth_m"])
                expected = dict(id=frame.metadata["observation_id"], stamp_ns=stamp.nanoseconds,
                                rgb_sha256=digest(frame.rgb), depth_sha256=digest(frame.depth),
                                frame=OPTICAL_FRAME, serial=SERIAL, intrinsics=frame.intrinsics,
                                shape=list(frame.depth.shape), cloud_points=int(valid.sum()))
                if receipt != expected:
                    raise ValueError(f"Upstream decoding differs from MuJoCo in {name}: {receipt}")
                results.append(dict(case=name, **receipt))
        if len({row["id"] for row in results}) != len(cases):
            raise ValueError("An observation ID was reused")
        return dict(topic=TOPIC, transport="ROS 2 Humble DDS, separate processes",
                    inference_executed=False, checked=len(results), cases=results)
    finally:
        try:
            if worker.is_alive():
                parent.send("stop")
        except (EOFError, BrokenPipeError):
            pass
        worker.join(timeout=3)
        if worker.is_alive():
            worker.terminate()
            worker.join()
        parent.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = run()
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    for case in report["cases"]:
        print(f"{case['case']}: {case['cloud_points']} points; RGB and depth SHA-256 match")
