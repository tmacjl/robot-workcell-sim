"""Run dual-arm sorting and validate the physical outcome in MuJoCo."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from layout import BIN_RIM_Z, CONTROL_DT, DT, ITEMS, ROOT, SIDES, bin_center
from motion import Kinematics, SCHEDULE, expert_actions

STAGES=("approach","descend","grip","lift","carry","place","release","return")
APERTURE_SPEED=.085
SERVO_MAX=2.75

def smooth(t):
    return t*t*t*(10+t*(-15+6*t))

def arm_targets(model,side):
    return np.array([model.actuator(f"{side}_J{i}").id for i in range(1,7)])

class Workcell:
    def __init__(self,record=False,model=None):
        self.m=model if model is not None else mj.MjModel.from_xml_path(str(ROOT/"workcell.xml"))
        self.d=mj.MjData(self.m)
        self.ik=Kinematics(self.m)
        self.home={s:self.m.qpos0[self.ik.q[s]].copy() for s in SIDES}
        self.acc={s:arm_targets(self.m,s) for s in SIDES}
        self.fingers={s:np.array([self.m.actuator(s+n+"_slide").id for n in ("_neg","_pos")]) for s in SIDES}
        self.finger_q={s:np.array([self.m.joint(s+n+"_slide").qposadr[0] for n in ("_neg","_pos")]) for s in SIDES}
        self.finger_v={s:np.array([self.m.joint(s+n+"_slide").dofadr[0] for n in ("_neg","_pos")]) for s in SIDES}
        self.pad={s:[self.m.geom(s+n+"_pad").id for n in ("_neg","_pos")] for s in SIDES}
        self.geoms=[self.m.geom(i).name for i in range(self.m.ngeom)]
        self.types=self.m.geom_contype.copy()
        self.record=record
        self.frames=[]; self.clock=[];self.events=[];self.itemlabels=[];self.placed=[]
        self.collisions=Counter();self.bad_arms=Counter();self.unintended=Counter()
        self.first_contact=None
        self.carry_contacts=None
        self.trace=[];self.completed=0;self.key="";self.stage="ready"

    def reset(self,seed=0,jitter=.012):
        mj.mj_resetData(self.m,self.d);rng=np.random.default_rng(seed)
        for side in SIDES:
            self.d.ctrl[self.acc[side]]=self.home[side]
            self.d.ctrl[self.fingers[side]]=.060
        for k in ITEMS:
            start=self.m.joint(k+"_free").qposadr[0]
            self.d.qpos[start:start+2]+=rng.uniform(-jitter,jitter,2)
            a=rng.uniform(-.10,.10)
            self.d.qpos[start+3:start+7]=[math.cos(a/2),0,0,math.sin(a/2)]
        self.frames.clear();self.clock.clear();self.events.clear();self.itemlabels.clear();self.placed.clear()
        self.collisions.clear();self.bad_arms.clear();self.unintended.clear();self.trace.clear()
        self.key="";self.stage="ready";self.completed=0;self.last_frame=-1
        mj.mj_forward(self.m,self.d)
        for _ in range(16):self.step()

    def step(self):
        mj.mj_step(self.m,self.d,nstep=round(CONTROL_DT/DT))
        c=self.d.contact.geom
        if len(c):
            t=self.types[c]
            robot=(t==2)|(t==4)
            outside=(robot.any(axis=1)) & ~((t==8).any(axis=1))
            if self.key:
                for a,b in c[robot.any(axis=1) & (t==8).any(axis=1)]:
                    robot_geom,item_geom=(a,b) if self.types[b]==8 else (b,a)
                    if item_geom!=self.item_geom or robot_geom not in self.pad[ITEMS[self.key][1]]:
                        pair=(self.geoms[robot_geom],self.geoms[item_geom])
                        self.unintended[pair]+=1
                        if self.first_contact is not None:
                            self.first_contact.setdefault(pair,float(self.d.time))
            for a,b in c[outside]:
                names=tuple(sorted([self.geoms[a],self.geoms[b]]))
                self.collisions[names]+=1
                if self.first_contact is not None:
                    self.first_contact.setdefault(names,float(self.d.time))
                if self.types[a] in (2,4) and self.types[b] in (2,4) and self.types[a]!=self.types[b]:
                    self.bad_arms[names]+=1
        if self.key:
            self.height=max(self.height,float(self.d.body(self.key).xpos[2])-self.start_z)
            pads=self.pad[ITEMS[self.key][1]]
            involved=c[(c==self.item_geom).any(axis=1)] if len(c) else c
            if self.stage=="place" and self.carry_contacts is not None:
                for a,b in involved:
                    other=b if a==self.item_geom else a
                    if self.types[other] in (1,8):
                        pair=(self.geoms[self.item_geom],self.geoms[other])
                        self.carry_contacts[pair]=self.carry_contacts.get(pair,0)+1
            self.both_count+=int(all(np.any(involved==p) for p in pads))
        if self.record and self.d.time-self.last_frame>=.05999:
            self.frames.append(self.d.qpos.copy());self.clock.append(self.d.time)
            self.events.append(self.stage);self.itemlabels.append(self.key);self.placed.append(self.completed)
            self.last_frame=self.d.time

    def hold(self,seconds):
        for _ in range(int(math.ceil(seconds/CONTROL_DT))):self.step()

    def grip(self,side,target,seconds):
        ids=self.fingers[side];start=float(self.d.ctrl[ids[0]])
        n=max(1,math.ceil(abs(target-start)/(APERTURE_SPEED*.5*CONTROL_DT)))
        for k in range(n):
            self.d.ctrl[ids]=start+(target-start)*(k+1)/n
            self.step()
        self.hold(seconds)

    def move_joints(self,side,end,min_time):
        ids=self.acc[side];start=self.d.ctrl[ids].copy()
        if not np.isfinite(end).all():raise ValueError("Nonfinite joint target")
        n=max(1,math.ceil(max(min_time,1.875*max(abs(end-start))/SERVO_MAX)/CONTROL_DT))
        for k in range(n):
            self.d.ctrl[ids]=start+smooth((k+1)/n)*(end-start);self.step()

    def resting_support(self,item_geom,floor):
        # A full bin can support a new item through waste already on its floor.
        edges={}
        for a,b in self.d.contact.geom:
            if (self.types[a]==8 and self.types[b]==8) or floor in (a,b):
                edges.setdefault(a,set()).add(b);edges.setdefault(b,set()).add(a)
        if floor in edges.get(item_geom,set()):return "floor"
        queue=[item_geom];seen=set(queue)
        while queue:
            for nxt in edges.get(queue.pop(),set())-seen:
                if nxt==floor:return "stack"
                seen.add(nxt);queue.append(nxt)
        return ""

    def plan(self,key,policy=None,demonstrations=None):
        side = ITEMS[key][1]
        observation = self.d.body(key).xpos.copy()
        if policy is None:
            actions = expert_actions(self.ik, key, observation, self.home[side])
        else:
            actions = policy.predict(key, observation[:2])
        result = self.execute_actions(key, actions)
        if result["success"] and demonstrations is not None:
            demonstrations.append((key, observation[:2].copy(), actions.copy()))
        return result

    def execute_actions(self, key, actions):
        """Apply a prepared command sequence. Object state is read here only for scoring."""
        actions = np.asarray(actions)
        if actions.shape != (len(SCHEDULE), 7) or not np.isfinite(actions).all():
            raise ValueError("Expected six finite joint targets and one finger opening per motion stage")
        d,m=self.d,self.m
        label,s,n,shape,(sx,sy),h,mass,_=ITEMS[key]
        self.key=key
        self.item_geom=m.geom(key+"_solid").id
        self.both_count=0;self.height=0.;self.start_z=float(d.body(key).xpos[2])
        start_cross=sum(self.bad_arms.values());start_hits=self.collisions.copy()
        start_unintended=self.unintended.copy()
        bx,by=bin_center(s,n)
        for (stage,seconds),action in zip(SCHEDULE,actions):
            self.stage=stage
            if stage in ("grip","release"):
                if stage=="grip":self.hold(.14)
                self.grip(s,float(action[-1]),seconds)
            else:
                self.move_joints(s,action[:6],seconds)
        floor=m.geom(f"{s}{n}_floor").id
        # Require 0.20 s of supported, slow motion after the gripper has left the bin.
        slow_steps=0
        for _ in range(80):
            self.step()
            velocity=np.linalg.norm(d.joint(key+"_free").qvel[:3])
            is_stable=velocity<.04 and bool(self.resting_support(self.item_geom,floor))
            slow_steps=(slow_steps+1) if is_stable else 0
            if slow_steps>=10:break
        bodypos=d.body(key).xpos.copy()
        support=self.resting_support(self.item_geom,floor)
        rot=d.geom_xmat[self.item_geom].reshape(3,3)
        if shape=="cylinder":
            bounds=sx*np.linalg.norm(rot[:,:2],axis=1)+h*np.abs(rot[:,2])
        else:
            bounds=np.abs(rot)@np.array([sx,sy,h])
        inside=bool(abs(bodypos[0]-bx)+bounds[0]<.140 and abs(bodypos[1]-by)+bounds[1]<.120 and bodypos[2]+bounds[2]<BIN_RIM_Z)
        speed=float(np.linalg.norm(d.joint(key+"_free").qvel[:3]))
        cross=sum(self.bad_arms.values())-start_cross
        extra=self.collisions-start_hits
        unintended=self.unintended-start_unintended
        passed=bool(inside and support and slow_steps>=10 and self.both_count>=3 and self.height>.07 and cross==0 and not extra and not unintended)
        self.completed+=int(passed)
        result=dict(item=key,bin=f"{s}{n}",lift_m=round(self.height,4),both_pad_samples=self.both_count,
                    inside=inside,support=support,bottom_contact=(support=="floor"),settled_speed_m_s=round(speed,4),
                    center_xy_error_m=round(float(np.linalg.norm(bodypos[:2]-[bx,by])),4),
                    interarm_contacts=cross,other_robot_contacts=sum(extra.values()),unintended_object_contacts=sum(unintended.values()),
                    success=passed)
        if unintended:
            result["unintended_pairs"]={"/".join(k):v for k,v in unintended.most_common(5)}
        if extra:
            result["robot_contact_pairs"]={"/".join(k):v for k,v in extra.most_common(6)}
        self.trace.append(result)
        self.key="";self.stage="ready";self.hold(.12)
        return result

    def save(self,directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        if self.frames:
            np.savez_compressed(directory/"replay.npz",qpos=self.frames,time=self.clock,
                                stage=self.events,item=self.itemlabels,completed=self.placed)
        (directory/"results.json").write_text(json.dumps(self.trace,indent=2,ensure_ascii=False)+"\n")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--items",nargs="+",choices=list(ITEMS),default=list(ITEMS))
    ap.add_argument("--out",type=Path,default=ROOT/"results")
    ap.add_argument("--jitter",type=float,default=.012)
    ap.add_argument("--record",action="store_true")
    ap.add_argument("--policy",choices=["expert","learned"],default="expert")
    args=ap.parse_args()
    cell=Workcell(record=args.record);cell.reset(args.seed,args.jitter)
    policy=None
    if args.policy=="learned":
        from policy import SortingPolicy
        policy=SortingPolicy.load(ROOT/"sorting_policy.npz")
    for key in args.items:
        r=cell.plan(key,policy)
        print(json.dumps(r),flush=True)
    cell.save(args.out)
    if not all(r["success"] for r in cell.trace):raise SystemExit(1)

if __name__=="__main__":main()
