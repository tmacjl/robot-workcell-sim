"""Export a same-state RGB-D observation of the sorting cell and check its geometry."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from layout import ITEMS, ROOT
from render import Camera, font

CAMERA = "workcell_rgbd"
WIDTH, HEIGHT = 640, 480
METRES_PER_UNIT = .001
MAX_Z_M = 2.0
DEPTH_STOPS_M = np.array([.35, .7, 1., 1.35, 1.7, MAX_Z_M])
_DEPTH_COLORS = np.array([[31, 36, 77], [38, 91, 139], [33, 156, 162],
                          [120, 197, 147], [219, 209, 123], [254, 230, 141]])
_DEPTH_RANGE = np.arange(round(MAX_Z_M / METRES_PER_UNIT) + 1) * METRES_PER_UNIT
DEPTH_PALETTE = np.stack([np.interp(_DEPTH_RANGE, DEPTH_STOPS_M, channel)
                          for channel in _DEPTH_COLORS.T], axis=1).astype("uint8")
DEPTH_PALETTE[0] = (30, 34, 37)

def rigid_transform(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(rotation).reshape(3, 3)
    transform[:3, 3] = translation
    return transform

def calibration(camera):
    model, data = camera.m, camera.d
    cam_id = model.camera(CAMERA).id
    focal = .5 * HEIGHT / np.tan(np.deg2rad(model.cam_fovy[cam_id]) * .5)
    intrinsics = np.array([[focal, 0, (WIDTH - 1) / 2],
                           [0, focal, (HEIGHT - 1) / 2], [0, 0, 1]])
    # The optical frame has X right, Y down, Z forward. MuJoCo cameras have Y up and -Z forward.
    optical_axes = data.cam_xmat[cam_id].reshape(3, 3) @ np.diag([1, -1, -1])
    world_from_optical = rigid_transform(optical_axes, data.cam_xpos[cam_id])
    base_from_optical = {}
    for side in ("L", "R"):
        base = data.body(side + "_base")
        world_from_base = rigid_transform(base.xmat, base.xpos)
        base_from_optical[side] = np.linalg.solve(world_from_base, world_from_optical).tolist()
    return intrinsics, world_from_optical, base_from_optical

def encode_depth(z_m):
    depth = np.zeros(z_m.shape, dtype=np.uint16)
    valid = np.isfinite(z_m) & (z_m > 0) & (z_m <= MAX_Z_M)
    depth[valid] = np.rint(z_m[valid] / METRES_PER_UNIT).astype(np.uint16)
    return depth

def optical_rays(u, v, K):
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    return np.stack((x, y, np.ones_like(x)), axis=-1)

def validate_geometry(camera, depth, K, world_from_optical):
    # Compare the exported image to analytic intersections with MuJoCo surfaces.
    # Object names and geometry enter this check only; the exported input has no labels.
    group = mj.MjvOption().geomgroup
    group = np.array(group, copy=True, dtype=np.uint8)
    origin = np.ascontiguousarray(world_from_optical[:3, 3])
    rotation = world_from_optical[:3, :3]
    gid = np.empty(1, dtype=np.int32)
    errors = {"table": [], "objects": []}
    object_names = set()
    table_id = camera.m.geom("table_top").id
    missing = 0
    for v in range(8, HEIGHT - 8, 12):
        for u in range(8, WIDTH - 8, 12):
            optical = optical_rays(u, v, K)
            ray_world = rotation @ optical
            ray_world /= np.linalg.norm(ray_world)
            distance = mj.mj_ray(camera.m, camera.d, origin, ray_world, group, 1, -1, gid)
            if distance <= 0:
                continue
            body = camera.m.body(int(camera.m.geom_bodyid[int(gid[0])])).name
            if gid[0] == table_id:
                surface = "table"
            elif body in ITEMS:
                surface = "objects"
            else:
                continue
            if depth[v, u] == 0:
                missing += 1
                continue
            # Do not mix front and rear surfaces at a raster edge.
            patch = depth[v-1:v+2, u-1:u+2].astype(np.int32)
            if patch.max() - patch.min() > 3:
                continue
            observed = origin + rotation @ (optical * depth[v, u] * METRES_PER_UNIT)
            reference = origin + ray_world * distance
            errors[surface].append(float(1000 * np.linalg.norm(observed - reference)))
            if surface == "objects":
                object_names.add(body)
    output = {"reference": "mj_ray geometry intersections in simulation",
              "sampling": "12-pixel grid; skip 3x3 windows spanning more than 3 mm in depth",
              "depth_unit_m": METRES_PER_UNIT, "interior_pixels": {},
              "checked_object_classes": sorted(object_names), "missing_depth_at_surface_samples": missing}
    for name, values in errors.items():
        output["interior_pixels"][name] = {"n": len(values), "median_3d_error_mm": None,
                                           "p95_3d_error_mm": None, "max_3d_error_mm": None}
        if values:
            output["interior_pixels"][name].update(
                median_3d_error_mm=round(float(np.median(values)), 4),
                p95_3d_error_mm=round(float(np.quantile(values,.95)), 4),
                max_3d_error_mm=round(float(np.max(values)), 4))
    return output

def save_point_cloud(directory, rgb, depth, K, stride=4):
    v, u = np.mgrid[0:HEIGHT:stride, 0:WIDTH:stride]
    z = depth[v, u] * METRES_PER_UNIT
    keep = z > 0
    points = optical_rays(u[keep], v[keep], K) * z[keep, None]
    vertices = np.empty(len(points), dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    vertices["xyz"] = points
    vertices["rgb"] = rgb[v[keep], u[keep]]
    header = ("ply\nformat binary_little_endian 1.0\ncomment ROS optical frame, metres\n"
              f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with (directory / "cloud_stride4.ply").open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(vertices.tobytes())
    return len(vertices)

def preview(rgb, depth):
    z_rgb = DEPTH_PALETTE[np.minimum(depth, len(DEPTH_PALETTE)-1)]
    canvas = Image.new("RGB", (1320, 586), "#142429")
    c = ImageDraw.Draw(canvas)
    c.text((14, 10), "Workcell camera / RGB", font=font(25), fill="#F3F5F0")
    c.text((666, 10), "Aligned depth / optical axis", font=font(25), fill="#F3F5F0")
    canvas.paste(Image.fromarray(rgb), (14, 52))
    canvas.paste(Image.fromarray(z_rgb), (666, 52))
    c.text((14, 547), "640 x 480  /  Simulated pinhole camera", font=font(17), fill="#C4D3D2")
    indices = np.linspace(round(DEPTH_STOPS_M[0]/METRES_PER_UNIT),len(DEPTH_PALETTE)-1,210).astype(int)
    bar = DEPTH_PALETTE[indices][None,:,:].repeat(12,axis=0)
    canvas.paste(Image.fromarray(bar), (730,555))
    c.text((667,547),"0.35 m",font=font(17),fill="#C4D3D2")
    c.text((950,547),"2.0 m    Gray: no return",font=font(17),fill="#C4D3D2")
    return canvas

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=ROOT / "results/replay.npz")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "results/rgbd")
    args = parser.parse_args()
    with np.load(args.replay, allow_pickle=False) as replay:
        if not 0 <= args.frame < len(replay["time"]):
            parser.error("Selected frame is outside the recorded trajectory")
        qpos = replay["qpos"][args.frame]
        sim_time = float(replay["time"][args.frame])
    model = mj.MjModel.from_xml_path(str(ROOT / "workcell.xml"))
    model.vis.quality.offsamples = 0
    camera = Camera(model, WIDTH, HEIGHT)
    try:
        rgb, z_m = camera.rgbd(qpos, CAMERA)
        K, world_from_optical, bases = calibration(camera)
        depth = encode_depth(z_m)
        args.out.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(args.out / "rgb.png")
        Image.fromarray(depth).save(args.out / "depth_mm.png")
        # Use the persisted image data for the point cloud and numerical checks.
        with Image.open(args.out / "rgb.png") as im:
            rgb = np.array(im.convert("RGB"))
        with Image.open(args.out / "depth_mm.png") as im:
            depth = np.asarray(im).astype(np.uint16)
        check = validate_geometry(camera, depth, K, world_from_optical)
    finally:
        camera.close()
    check["valid_depth_pixels"] = int(np.count_nonzero(depth))
    check["decimated_cloud_points"] = save_point_cloud(args.out, rgb, depth, K)
    packet = {"source": "MuJoCo fixed test camera; assumed intrinsics and extrinsics",
              "frame_id": "sim_color_optical_frame", "camera_serial": "SIM_DUCO_01",
              "observation_id": f"sim-replay-{args.frame}", "simulation_time_ns": round(sim_time * 1e9),
              "width": WIDTH, "height": HEIGHT, "rgb": "rgb.png", "color_encoding": "rgb8",
              "aligned_depth": "depth_mm.png", "depth_encoding": "16UC1", "depth_scale_m": METRES_PER_UNIT,
              "invalid_depth_value": 0, "max_valid_depth_m": MAX_Z_M, "K": K.tolist(),
              "distortion_model": "rectified pinhole; no distortion",
              "T_world_from_optical": world_from_optical.tolist(), "T_base_from_optical": bases}
    for name, content in [("frame.json", packet), ("geometry_check.json", check)]:
        (args.out / name).write_text(json.dumps(content, indent=2) + "\n")
    preview(rgb, depth).save(args.out / "RGBD_Preview.png")
    print(json.dumps(check, ensure_ascii=False))

if __name__ == "__main__":
    main()
