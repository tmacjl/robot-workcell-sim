"""RGB-D perception for the simulated sorting table, using MobileSAM and geometric jaw grasps on CPU."""
import hashlib
import json
from pathlib import Path
import sys
import time
import warnings

import cv2
import numpy as np
from rgbd_probe import optical_rays

ROOT = Path(__file__).resolve().parent
BACKEND = "mobilesam_rgbd_jaws_cpu_v1"
MODEL_SHA256 = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"


def normalize(x):
    return x / max(np.linalg.norm(x), 1e-10)


def point_image(frame, world_camera):
    intr = frame.intrinsics
    if frame.depth.ndim != 2 or frame.rgb.dtype != np.uint8 or frame.rgb.shape != (*frame.depth.shape, 3):
        raise ValueError("A registered RGB image and depth map of the same size are required")
    values = [intr[k] for k in ("fx", "fy", "cx", "cy", "meters_per_unit", "max_depth_m")]
    if not np.isfinite(values).all() or min(intr[k] for k in ("fx", "fy", "meters_per_unit", "max_depth_m")) <= 0:
        raise ValueError("Invalid camera calibration")
    z = frame.depth.astype(float) * intr["meters_per_unit"]
    v, u = np.nonzero((z > 0) & (z < intr["max_depth_m"]))
    k = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]])
    optical = (optical_rays(u, v, k) * z[v, u, None]).astype(np.float32)
    xyz = np.full((*z.shape, 3), np.nan, dtype=np.float32)
    xyz[v, u] = np.einsum("nj,ij->ni", optical, world_camera[:3, :3]) + world_camera[:3, 3]
    return xyz


class Segmenter:
    def __init__(self, threads=4):
        import torch
        vendor = ROOT / "cpu_vendor/MobileSAM"
        from_path = str(vendor)
        if from_path not in sys.path:
            sys.path.insert(0, from_path)
        with warnings.catch_warnings():
            # Both pinned packages register the same TinyViT names. This backend selects the vendored model.
            warnings.filterwarnings("ignore", message=r"Overwriting tiny_vit_.* in registry with mobile_sam\.",
                                    category=UserWarning)
            from mobile_sam import SamPredictor, sam_model_registry

        ckpt = vendor / "weights/mobile_sam.pt"
        if hashlib.sha256(ckpt.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError("MobileSAM checkpoint differs from the packaged weights")
        torch.set_num_threads(threads)
        cv2.ocl.setUseOpenCL(False)
        self.torch = torch
        net = sam_model_registry["vit_t"](checkpoint=str(ckpt)).to("cpu").eval()
        self.predictor = SamPredictor(net)
        self.device = str(next(net.parameters()).device)

    def masks(self, rgb, xyz, surface, depth_mm, background_mm):
        x, y, z = np.moveaxis(xyz, -1, 0)
        xmin, xmax, ymin, ymax = surface["bounds"]
        height = z - surface["z"]
        visible = ((height > .008) & (height < .16) & (x > xmin) & (x < xmax) &
                   (y > ymin) & (y < ymax))
        if depth_mm.shape != background_mm.shape:
            raise ValueError("Observation and empty-station reference must use the same camera")
        visible &= (depth_mm > 0) & (background_mm.astype(np.int32)-depth_mm >= 6)
        kernel = np.ones((3, 3), np.uint8)
        footprint = cv2.morphologyEx(visible.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        num, components, stats, _ = cv2.connectedComponentsWithStats(footprint)
        proposals = [i for i in range(1, num) if 80 <= stats[i, cv2.CC_STAT_AREA] <= 14000]
        if not proposals:
            return []
        height_px, width = rgb.shape[:2]
        results = []
        with self.torch.inference_mode():
            self.predictor.set_image(rgb)
            for index in proposals:
                x0, y0, w, h, _ = stats[index]
                region = (components == index) & visible
                box = np.array([max(0, x0-3), max(0, y0-3), min(width-1, x0+w+2),
                                min(height_px-1, y0+h+2)], dtype=np.float32)
                dist = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
                pv, pu = np.unravel_index(np.argmax(dist), dist.shape)
                masks, scores, _ = self.predictor.predict(point_coords=np.float32([[pu, pv]]),
                        point_labels=np.array([1]), box=box, multimask_output=True)
                intersections = np.count_nonzero(masks & region, axis=(1, 2))
                unions = np.count_nonzero(masks | region, axis=(1, 2))
                overlaps = intersections / np.maximum(unions, 1)
                best = int(np.argmax(overlaps))
                mask = masks[best] & region
                if overlaps[best] >= .48 and np.count_nonzero(mask) >= 70:
                    results.append((mask, dict(bbox=[int(t) for t in box], mask_px=int(mask.sum()),
                                   sam_depth_iou=float(overlaps[best]), sam_score=float(scores[best]))))
        return results


def observed_shape(points, table_z):
    height = float(np.percentile(points[:, 2], 97) - table_z)
    # High points reduce the viewpoint bias of the visible sidewall. Use the larger footprint
    # when the object has a narrow cap. Dimensions and jaw height come from this observation.
    upper = points[points[:, 2] > table_z + .48*height]
    rect = cv2.minAreaRect(np.ascontiguousarray(upper[:, :2], dtype=np.float32))
    corners = cv2.boxPoints(rect).astype(float)
    edges = np.roll(corners, -1, axis=0)-corners
    sizes = np.linalg.norm(edges, axis=1)
    return np.array(rect[0]), height, normalize(edges[np.argmin(sizes)]), sorted((sizes[0], sizes[1]))


def appearance(rgb_pixels, points, table_z):
    hsv = cv2.cvtColor(rgb_pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(rgb_pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    parts = []
    for values, bins, limits, weight in ((hsv[:, 0][hsv[:, 1]>32], 18, (0, 180), .68),
            (hsv[:, 1], 8, (0, 256), .62), (hsv[:, 2], 8, (0, 256), .36),
            (lab[:, 1], 12, (68, 188), .44), (lab[:, 2], 12, (68, 188), .44)):
        hist, _ = np.histogram(values, bins=bins, range=limits)
        parts.extend(weight * np.sqrt(hist / max(len(hsv), 1)))
    _, height, _, (short, long) = observed_shape(points, table_z)
    parts.extend([height*11, short*6, long*6])
    return np.asarray(parts, np.float32)


class WasteClassifier:
    """Nearest labelled RGB-D exemplars calibrated on separate single-asset captures."""
    def __init__(self, references):
        with np.load(references, allow_pickle=False) as data:
            self.labels, self.examples = data["labels"].copy(), data["features"].copy()
            self.background = data["background_mm"].copy()
            self.world_camera = data["world_camera"].copy()
            self.camera_k = data["camera_k"].copy()

    def classify(self, feature):
        distances = np.linalg.norm(self.examples - feature[None, :], axis=1)
        ranked = sorted((float(np.min(distances[self.labels == name])), str(name))
                        for name in np.unique(self.labels))
        best, label = ranked[0]
        margin = ranked[1][0] - best
        label = label if best < .78 and margin > .045 else None
        return label, best, margin


def geometric_grasps(points, surface, world_camera, home_tcp):
    center, height, narrow, sizes = observed_shape(points, surface["z"])
    home_axis = normalize(home_tcp[:2, 0])
    # Nearly circular footprints have no stable principal axis. Use the calibrated rest orientation.
    if sizes[1]/max(sizes[0], 1e-6) < 1.16:
        narrow = home_axis
    if np.dot(narrow, home_axis) < 0:
        narrow = -narrow
    down = np.array([0., 0., -1.])
    away = normalize(center - home_tcp[:2, 3])
    pad_envelope = np.asarray(surface["open_pad_bounds_tcp_m"])
    candidates = []
    for jaw, tilt in ((narrow, 0.), (home_axis, 0.), (narrow, 20.), (home_axis, 27.),
                      (np.array([-narrow[1], narrow[0]]), 0.)):
        jaw = jaw.copy()
        if np.dot(jaw, home_axis) < 0:
            jaw *= -1
        along_jaw = points[:, 0] * jaw[0] + points[:, 1] * jaw[1]
        spread = np.percentile(along_jaw, [1, 99])
        width = float(spread[1]-spread[0] + .004)
        if not .009 < width <= .107:
            continue
        angle = np.deg2rad(tilt)
        a = normalize(down*np.cos(angle) + np.r_[away, 0.]*np.sin(angle))
        c = np.r_[jaw, 0.]
        c = normalize(c - np.dot(c, a)*a)
        lateral = np.cross(a, c)
        # The open pads extend to each side of the measured centre. Both lower corners
        # must clear the table during a tilted descent, before the jaws touch the object.
        min_z = float(pad_envelope @ np.abs([c[2], lateral[2], a[2]])) + .002
        jaw_z = max(.50*height, min_z)
        if jaw_z > height-.003:
            continue
        world = np.eye(4)
        world[:3, :3] = np.column_stack((a, c, lateral))
        world[:3, 3] = np.r_[center, surface["z"] + jaw_z]
        matrix = np.linalg.solve(world_camera, world)
        if any(np.allclose(matrix, np.asarray(old["T_camera_grasp"]), atol=.002) for old in candidates):
            continue
        score = float(np.clip(.99 - 1.3*width - tilt*.0012, 0, 1))
        candidates.append(dict(candidate_id=len(candidates)+1, score=score, width_m=width, depth_m=0.,
                               T_camera_grasp=matrix.tolist(), translation_m=matrix[:3, 3].tolist(),
                               rotation_matrix=matrix[:3, :3].tolist()))
    return candidates


class CpuVision:
    def __init__(self, surface, routes, world_camera, home, references, threads=4):
        self.surface = surface
        self.routes = routes
        self.world_camera = np.asarray(world_camera)
        self.home = home
        self.segmenter = Segmenter(threads)
        self.classifier = WasteClassifier(references)
        np.testing.assert_allclose(self.world_camera, self.classifier.world_camera, atol=1e-6)

    @classmethod
    def from_profile(cls, profile, references, threads=4):
        from garbage_sorting.control.tcp_cycle import pose_matrix
        from garbage_sorting.coordination.config import load_batch_settings

        station = json.loads((profile / "simulation.json").read_text())
        if not station.get("simulation_only"):
            raise ValueError("This CPU backend requires a simulation profile")
        cfg_dir = profile / "configs/planning"
        cfg = {side: load_batch_settings(cfg_dir / f"{arm}_arm.tcp_cycle.local.json", arm)
               for side, arm in (("L", "left"), ("R", "right"))}
        world_camera = cfg["L"]["calibration"]["T_wobj_camera"]
        home = {side: pose_matrix(data["home"]["tcp_pose_m_rad"]) for side, data in cfg.items()}
        return cls(station["vision_surface"], station["routes"], world_camera, home, references, threads)

    def infer(self, frame, observation_id, class_ids=(), overlay=None):
        t = time.perf_counter()
        xyz = point_image(frame, self.world_camera)
        start_masks = time.perf_counter()
        intr = frame.intrinsics
        np.testing.assert_allclose([intr["fx"], intr["fy"], intr["cx"], intr["cy"]],
             self.classifier.camera_k[[0,1,0,1], [0,1,2,2]], atol=1e-5)
        masks = self.segmenter.masks(frame.rgb, xyz, self.surface, frame.depth, self.classifier.background)
        start_grasps = time.perf_counter()
        objects = []
        canvas = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR) if overlay is not None else None
        for instance, (mask, info) in enumerate(masks, start=1):
            pts = xyz[mask]
            label, distance, margin = self.classifier.classify(appearance(frame.rgb[mask], pts, self.surface["z"]))
            info.update(instance_id=instance, class_id=label, class_distance=distance, class_margin=margin)
            info["grasps"] = []
            if label and (not class_ids or label in class_ids):
                side = self.routes[label][0]
                info["arm"] = {"L":"left", "R":"right"}[side]
                info["grasps"] = geometric_grasps(pts, self.surface, self.world_camera, self.home[side])
            objects.append(info)
            if canvas is not None:
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(canvas, contours, -1, (60, 245, 160), 2)
                x, y = info["bbox"][:2]
                cv2.putText(canvas, label or "unknown", (x, max(15, y-4)), cv2.FONT_HERSHEY_SIMPLEX,
                            .47, (15, 15, 15), 3, cv2.LINE_AA)
                cv2.putText(canvas, label or "unknown", (x, max(15, y-4)), cv2.FONT_HERSHEY_SIMPLEX,
                            .47, (128, 255, 209), 1, cv2.LINE_AA)
        now = time.perf_counter()
        if canvas is not None and not cv2.imwrite(str(overlay), canvas):
            raise OSError(f"Could not save {overlay}")
        return dict(observation_id=observation_id, backend=BACKEND, objects=objects,
                    image_sha256=hashlib.sha256(frame.rgb.tobytes()).hexdigest(),
                    timings=dict(point_cloud_s=start_masks-t, segmentation_s=start_grasps-start_masks,
                                 classify_and_grasp_s=now-start_grasps, perception_s=now-t))
