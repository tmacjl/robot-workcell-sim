"""Numerical IK on the six exact URDF axes. All simulation motion is position-actuated."""
from time import perf_counter

import numpy as np
import mujoco as mj

from layout import ITEMS, SIDES, bin_center, park, sign

# Fingers close along world X. Either sign is equivalent with these symmetric pads.
def tool_rotation(side):
    return np.diag([1.,-1.,-1.]) if side=="L" else np.diag([-1.,1.,-1.])

class Kinematics:
    def __init__(self,model):
        self.model=model
        self.data=mj.MjData(model)
        self.q={s:np.array([model.joint(f"{s}_J{i}").qposadr[0] for i in range(1,7)]) for s in SIDES}
        self.v={s:np.array([model.joint(f"{s}_J{i}").dofadr[0] for i in range(1,7)]) for s in SIDES}
        self.ids={s:model.site(s+"_tcp").id for s in SIDES}
        self.limits={s:np.stack([model.joint(f"{s}_J{i}").range for i in range(1,7)]) for s in SIDES}
        self.jp=np.zeros((3,model.nv));self.jr=self.jp.copy()
        self.solve_calls=0
        self.solve_wall_s=0.

    def solve(self,side,target,seed,rotation=None):
        started=perf_counter()
        self.solve_calls+=1
        try:
            return self._solve(side,target,seed,rotation)
        finally:
            self.solve_wall_s+=perf_counter()-started

    def _solve(self,side,target,seed,rotation):
        d=self.data; pos=np.asarray(target); rot=tool_rotation(side) if rotation is None else rotation
        site=self.ids[side]
        x=self.q[side]; v=self.v[side]; lim=self.limits[side]
        d.qpos[x]=np.clip(seed,lim[:,0]+.004,lim[:,1]-.004)
        for step in range(125):
            mj.mj_kinematics(self.model,d);mj.mj_comPos(self.model,d)
            delta=pos-d.site_xpos[site]
            mat=rot @ d.site_xmat[site].reshape(3,3).T
            qrot=np.zeros(4);mj.mju_mat2Quat(qrot,np.ascontiguousarray(mat.ravel()))
            if qrot[0]<0:qrot=-qrot
            length=np.linalg.norm(qrot[1:])
            err=qrot[1:]*(2*np.arctan2(length,qrot[0])/max(length,1e-14))
            if np.linalg.norm(delta)<.00030 and np.linalg.norm(err)<.0025:
                return d.qpos[x].copy()
            mj.mj_jacSite(self.model,d,self.jp,self.jr,site)
            jac=np.vstack([self.jp[:,v],.23*self.jr[:,v]])
            rhs=np.r_[delta,.23*err]
            correction=jac.T @ np.linalg.solve(jac@jac.T+.00030*np.eye(6),rhs)
            correction*=min(1.,.26/max(1e-9,np.max(abs(correction))))
            d.qpos[x]=np.clip(d.qpos[x]+correction,lim[:,0]+.004,lim[:,1]-.004)
        return None

    def near(self,side,point,seed):
        q=self.solve(side,point,seed)
        if q is None:raise ValueError(f"IK did not reach {side} {np.round(point,3)}")
        return q

# Durations are lower bounds. Motion is stretched to respect the controller speed limit.
SCHEDULE = (
    ("approach",.63),("descend",.32),("descend",.42),("grip",.22),
    ("lift",.42),("lift",.45),("carry",.55),("carry",.55),("place",.53),
    ("release",.18),("return",.45),("return",.64),
)

def expert_actions(ik,key,position,home, *, grasp_rotation=None):
    """Twelve skill waypoints, each with six joint positions and one finger half-opening."""
    x,y,z=position
    _,side,index,*_=ITEMS[key]
    bx,by=bin_center(side,index)
    cruise=1.005 if key in ("plastic_bag","other_plastic") else 1.015
    # At the back of the belt, a lower approach leaves clearance between J2 and the wrist.
    hover=min(cruise,.975) if y>.075 else cruise
    points=[(x,y,hover),(x,y,z+.063),(x,y,z+.003),None,
            (x,y,z+.07),(x,y,hover),(sign(side)*.415,(y+by)/2,cruise),
            (bx,by,cruise),(bx,by,.865),None,(bx,by,cruise),park(side)]
    seed=home.copy();opening=.060;actions=[]
    for (stage,_),point in zip(SCHEDULE,points):
        if stage=="grip":opening=.002
        elif stage=="release":opening=.060
        if point is not None:
            rotation = grasp_rotation if stage in ("approach", "descend", "lift") else None
            seed = ik.solve(side, point, seed, rotation=rotation)
            if seed is None:
                raise ValueError(f"IK did not reach {side} {stage} waypoint")

        actions.append(np.r_[seed,opening])
    return np.array(actions)
