"""RGB-D input adapter for the live DucoSorting MuJoCo workcell."""
from uuid import uuid4

import numpy as np

from render import Camera
from rgbd_probe import CAMERA, HEIGHT, MAX_Z_M, METRES_PER_UNIT, WIDTH, calibration, encode_depth


class SimRgbdCamera:
    """Capture fresh MuJoCo observations on the thread that advances this workcell."""

    def __init__(self, model, *, stream_id=None, software=False):
        self.renderer = Camera(model, WIDTH, HEIGHT, software=software)
        self.stream_id = stream_id or uuid4().hex
        self.sequence = 0
        self.last_time_ns = None

    def capture(self, state):
        """Return RGB8, registered optical depth in mm, and metadata for one simulation state."""
        stamp_ns = round(float(state.time) * 1_000_000_000)
        if self.last_time_ns is not None and stamp_ns <= self.last_time_ns:
            raise ValueError("Advance simulation time before capturing a new observation. Start a new camera session after a reset.")
        qpos = state.qpos.copy()
        rgb, z_m = self.renderer.rgbd(qpos, CAMERA)
        k, world_from_optical, bases = calibration(self.renderer)
        depth_mm = encode_depth(z_m)
        self.sequence += 1
        self.last_time_ns = stamp_ns
        metadata = {
            "observation_id": f"sim-{self.stream_id}-{self.sequence}",
            "frame_id": "sim_color_optical_frame", "simulation_time_ns": stamp_ns,
            "camera_serial": "SIM_DUCO_01", "width": WIDTH, "height": HEIGHT,
            "color_encoding": "rgb8", "depth_encoding": "16UC1",
            "depth_scale_m": METRES_PER_UNIT, "invalid_depth_value": 0, "max_valid_depth_m": MAX_Z_M,
            "K": k.tolist(), "distortion_model": "rectified pinhole",
            "T_world_from_optical": world_from_optical.tolist(), "T_base_from_optical": bases,
        }
        return np.array(rgb, copy=True, order="C"), depth_mm, metadata

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
