"""Clearance for a load carried by the CPU workcell's parallel-jaw gripper."""
import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree


# Radius around the TCP covering the eight rigid sorting fixtures, plus the
# allowance for depth sampling and tracking error. Units are metres.
LOAD_RADIUS_M = .085
CLEARANCE_M = .008


def observed_foreground(frame, background_mm):
    """Back-project visible foreground from the same calibrated RGB-D capture as the grasp."""
    depth = frame.depth[::2,::2]
    background = background_mm[::2,::2]
    if depth.shape != background.shape:
        raise ValueError("Carry clearance requires the calibrated depth resolution")
    changed = (background == 0) | (background.astype(np.int32) - depth >= 6)
    row,col = np.nonzero((depth > 0) & changed)
    intr = frame.intrinsics
    z = depth[row,col] * intr["meters_per_unit"]
    optical = np.column_stack(((2*col-intr["cx"])*z/intr["fx"],
                               (2*row-intr["cy"])*z/intr["fy"],z))
    world = np.asarray(frame.metadata["T_world_from_optical"])
    return optical @ world[:3,:3].T + world[:3,3]


class LoadClearance:
    def __init__(self, cell, side, visible_points):
        self.model = cell.m
        self.tcp = cell.m.site(side+"_tcp").id
        self.cloud = cKDTree(visible_points) if len(visible_points) else None
        other = 4 if side == "L" else 2
        self.ids = np.flatnonzero((cell.types==1) | (cell.types==other))
        kinds = cell.m.geom_type[self.ids]
        self.box = kinds == mj.mjtGeom.mjGEOM_BOX
        self.cylinder = kinds == mj.mjtGeom.mjGEOM_CYLINDER
        self.plane = kinds == mj.mjtGeom.mjGEOM_PLANE
        self.size = cell.m.geom_size[self.ids]

    def check(self, data):
        center = data.site_xpos[self.tcp]
        margin = LOAD_RADIUS_M + CLEARANCE_M
        offset = center - data.geom_xpos[self.ids]
        local = np.einsum("ni,nij->nj",offset,data.geom_xmat[self.ids].reshape(-1,3,3))
        # Mesh bounding spheres are conservative. For station primitives compute
        # point-to-surface clearance exactly in their local coordinates.
        dist = np.linalg.norm(offset,axis=1) - self.model.geom_rbound[self.ids]
        box_gap = np.abs(local[self.box]) - self.size[self.box]
        dist[self.box] = np.linalg.norm(np.maximum(box_gap,0.),axis=1)
        cylinders = local[self.cylinder]
        radial = np.linalg.norm(cylinders[:,:2],axis=1) - self.size[self.cylinder,0]
        axial = np.abs(cylinders[:,2]) - self.size[self.cylinder,1]
        dist[self.cylinder] = np.hypot(np.maximum(radial,0.),np.maximum(axial,0.))
        dist[self.plane] = local[self.plane,2]
        closest = int(np.argmin(dist))
        if dist[closest] < margin:
            raise ValueError("Loaded TCP approaches " + self.model.geom(self.ids[closest]).name)
        if self.cloud is not None and self.cloud.query(center,k=1)[0] < margin:
            raise ValueError("Loaded TCP approaches observed RGB-D foreground")
