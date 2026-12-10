"""Connect the simulated RGB-D camera to the phase-II ROS 2 perception stack."""
import argparse
from pathlib import Path

import numpy as np

TOPIC = "/perception/rgbd"
OPTICAL_FRAME = "camera_color_optical_frame"
SERIAL = "SIM_DUCO_01"


def to_dataset_frame(rgb, depth, meta):
    from garbage_sorting.hardware.cameras.realsense import RGBDFrame

    k = np.asarray(meta["K"], dtype=float).reshape(3, 3)
    if (rgb.dtype != np.uint8 or depth.dtype != np.uint16 or
            rgb.shape != (*depth.shape, 3) or depth.shape != (meta["height"], meta["width"])):
        raise ValueError("Expected aligned RGB8 and uint16 depth matching the camera dimensions")
    if meta["camera_serial"] != SERIAL:
        raise ValueError("Expected the simulated DUCO camera")
    intrinsics = dict(fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2],
                      meters_per_unit=meta["depth_scale_m"], max_depth_m=meta["max_valid_depth_m"])
    info = dict(meta, serial_number=SERIAL, ros_frame_id=OPTICAL_FRAME)
    return RGBDFrame(rgb, depth, intrinsics, info)


def message_for(frame, stamp):
    from garbage_sorting.coordination.ros_nodes import image_message
    from garbage_sorting_interfaces.msg import RGBDFrame

    msg = RGBDFrame()
    msg.header.stamp = stamp
    # The original arm planner validates this exact name. The serial still identifies the virtual camera.
    msg.header.frame_id = OPTICAL_FRAME
    msg.camera_serial = frame.metadata["serial_number"]
    msg.observation_id = frame.metadata["observation_id"]
    msg.rgb = image_message(frame.rgb, "rgb8", msg.header)
    msg.depth = image_message(frame.depth.astype("<u2", copy=False), "16UC1", msg.header)
    intr = frame.intrinsics
    fx, fy, cx, cy = (float(intr[key]) for key in ("fx", "fy", "cx", "cy"))
    info = msg.camera_info
    info.header = msg.header
    info.height, info.width = frame.depth.shape
    info.distortion_model, info.d = "plumb_bob", [0.0] * 5
    info.k = [fx, 0., cx, 0., fy, cy, 0., 0., 1.]
    info.r = np.eye(3).ravel().tolist()
    info.p = [fx, 0., cx, 0., 0., fy, cy, 0., 0., 0., 1., 0.]
    msg.meters_per_unit = float(intr["meters_per_unit"])
    msg.max_depth_m = float(intr["max_depth_m"])
    return msg


def read_sample(directory):
    import json
    import cv2

    meta = json.loads((directory / "frame.json").read_text())
    rgb = cv2.imread(str(directory / "rgb.png"), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(directory / "depth_mm.png"), cv2.IMREAD_UNCHANGED)
    if rgb is None or depth is None:
        raise ValueError(f"Missing camera image in {directory}")
    return to_dataset_frame(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), depth, meta)


def publish(rate):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from garbage_sorting.coordination.ros_nodes import configure_rgbd_transport
    from garbage_sorting_interfaces.msg import RGBDFrame
    from sim_camera import SimRgbdCamera
    from simulate import Workcell

    cell = Workcell()
    cell.reset(seed=42, jitter=0.)
    cell.m.vis.quality.offsamples = 0
    configure_rgbd_transport()
    rclpy.init()
    node = rclpy.create_node("mujoco_rgbd_camera")
    try:
        tx = node.create_publisher(RGBDFrame, TOPIC, qos_profile_sensor_data)
        with SimRgbdCamera(cell.m) as camera:
            def publish_next():
                cell.hold(1 / rate)
                # The unmodified action waits for a new image stamped after goal receipt on its ROS clock.
                stamp = node.get_clock().now().to_msg()
                tx.publish(message_for(to_dataset_frame(*camera.capture(cell.d)), stamp))

            node.create_timer(1 / rate, publish_next)
            rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    live = modes.add_parser("publish", help="Continuously render fresh MuJoCo observations and publish RGBDFrame")
    live.add_argument("--hz", type=float, default=5.)
    export = modes.add_parser("export", help="Convert a testkit capture using the original dataset writer")
    export.add_argument("sample", type=Path)
    export.add_argument("destination", type=Path)
    opts = parser.parse_args()
    if opts.mode == "export":
        print(read_sample(opts.sample).save(opts.destination))
    elif 0.1 <= opts.hz <= 50:
        try:
            publish(opts.hz)
        except KeyboardInterrupt:
            pass
    else:
        parser.error("--hz must be between 0.1 and 50")


if __name__ == "__main__":
    main()
