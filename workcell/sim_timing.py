"""Time-parameterize MuJoCo servo paths using stage-specific speed and acceleration limits."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from layout import CONTROL_DT
from simulate import SERVO_MAX


@dataclass(frozen=True)
class ServoPath:
    # One reference per controller tick; the initial position is already applied.
    targets: np.ndarray


def sample_path(points, speed_deg_s, accel_deg_s2, linear=None):
    """Continuous joint references along one move, starting and ending at rest.

    For a straight Cartesian move, IK knots are equally spaced along the target
    translation/slerp. 'linear' gives its length, translation speed and acceleration.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 6 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Expected two or more finite six-joint positions")
    if not np.isfinite([speed_deg_s, accel_deg_s2]).all() or min(speed_deg_s, accel_deg_s2) <= 0:
        raise ValueError("Joint speed and acceleration limits must be finite and positive")
    if linear is not None:
        length, speed, acceleration = linear
        if not np.isfinite(linear).all() or length < 0 or min(speed, acceleration) <= 0:
            raise ValueError("Invalid Cartesian path length, speed or acceleration")
    joint_v = min(math.radians(speed_deg_s), SERVO_MAX)
    joint_a = math.radians(accel_deg_s2)
    if np.max(np.abs(points-points[0]))<1e-12:
        return points[-1:].copy()
    intervals = len(points)-1
    curve = PchipInterpolator(np.linspace(0.,1.,len(points)),points,axis=0)
    grid = np.linspace(0.,1.,1+intervals*max(6,math.ceil(32/intervals)))
    ds = grid[1]-grid[0]
    # At each position bound joint velocity q' sdot, and reserve acceleration
    # for both curvature (q'' sdot^2) and tangent acceleration (q' sddot).
    tangent = np.maximum(np.abs(curve(grid,1)),1e-12)
    curvature = np.maximum(np.abs(curve(grid,2)),np.abs(curve(np.maximum(grid-1e-9,0.),2)))
    vmax = np.minimum((joint_v/tangent).min(axis=1),
                      np.sqrt(.5*joint_a/np.maximum(curvature,1e-12)).min(axis=1))
    budget = np.maximum(joint_a-curvature*vmax[:,None]**2,.5*joint_a)
    amax = (budget/tangent).min(axis=1)
    if linear is not None and length > 1e-12:
        vmax = np.minimum(vmax, speed/length)
        amax = np.minimum(amax, acceleration/length)
    # Forward acceleration and backward braking envelopes meet at the lowest
    # feasible speed ceiling. Stops occur at motion endpoints, not every IK knot.
    step_a = np.minimum(amax[:-1],amax[1:])
    v2 = vmax**2
    v2[0] = v2[-1] = 0.
    for i,a in enumerate(step_a):
        v2[i+1] = min(v2[i+1], v2[i]+2*a*ds)
    for i in range(len(step_a)-1,-1,-1):
        v2[i] = min(v2[i],v2[i+1]+2*step_a[i]*ds)
    velocity = np.sqrt(v2)
    interval_t = 2*ds/(velocity[:-1]+velocity[1:])
    times = np.r_[0.,np.cumsum(interval_t)]
    interval_a = np.diff(velocity)/interval_t
    ticks = max(1,math.ceil(times[-1]/CONTROL_DT))
    while True:
        sample_t = np.linspace(0.,times[-1],ticks+1)
        idx = np.clip(np.searchsorted(times,sample_t,side="right")-1,0,len(interval_t)-1)
        dt = sample_t-times[idx]
        s = np.clip(grid[idx]+velocity[idx]*dt+.5*interval_a[idx]*dt**2,0.,1.)
        s[0],s[-1] = 0.,1.
        reference = curve(s)
        # Check the exact discrete references, including entry and exit at rest.
        joint_vel = np.diff(reference,axis=0)/CONTROL_DT
        zeros = np.zeros((1,points.shape[1]))
        joint_acc = np.diff(joint_vel,axis=0,prepend=zeros,append=zeros)/CONTROL_DT
        stretch = max(np.abs(joint_vel).max()/joint_v, np.sqrt(np.abs(joint_acc).max()/joint_a))
        if linear is not None and length>1e-12:
            tcp_vel = length*np.diff(s)/CONTROL_DT
            tcp_acc = np.diff(tcp_vel,prepend=0.,append=0.)/CONTROL_DT
            stretch = max(stretch,np.abs(tcp_vel).max()/speed,np.sqrt(np.abs(tcp_acc).max()/acceleration))
        if stretch <= 1.+1e-9:
            return reference[1:]
        ticks = max(ticks+1,math.ceil(ticks*stretch*1.005))
