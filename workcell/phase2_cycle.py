"""Run one original perception/planning cycle with MuJoCo as camera and actuator."""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import time
from uuid import uuid4

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from garbage_sorting.control.tcp_cycle import TcpCycleExecutor, linear_accel_override, linear_speed_override
from garbage_sorting.coordination.arm_planning import iter_candidate_plans
from garbage_sorting.coordination.config import load_batch_settings, load_taxonomy
from layout import BIN_RIM_Z, CONTROL_DT, ITEMS, bin_center
from phase2_camera import SERIAL, TOPIC, message_for, to_dataset_frame
from phase2_check import setup_scene
from rgbd_probe import rigid_transform
from sim_camera import SimRgbdCamera
from sim_carry import LoadClearance
from sim_timing import ServoPath, sample_path
from simulate import Workcell


def tcp_pose(cell, side):
    site = cell.d.site(side + "_tcp")
    return rigid_transform(site.xmat, site.xpos)


def check_path(cell, side, commands, *, load_clearance=None):
    """Screen self, second-arm and station contacts along the resolved joint path."""
    data = mj.MjData(cell.m)
    data.qpos[:] = cell.d.qpos
    indices = cell.ik.q[side]
    previous = data.qpos[indices].copy()
    if load_clearance is not None:
        mj.mj_kinematics(cell.m,data)
        load_clearance.check(data)
    for action, segments in commands:
        targets = segments.targets if isinstance(segments,ServoPath) else (q for q,_ in segments)
        for target in targets:
            samples = max(1, math.ceil(np.max(np.abs(target-previous))/.03))
            for i in range(1, samples+1):
                data.qpos[indices] = previous + (target-previous)*(i/samples)
                mj.mj_fwdPosition(cell.m, data)
                if load_clearance is not None:
                    load_clearance.check(data)
                for contact in data.contact:
                    a, b = contact.geom
                    categories = (cell.types[a], cell.types[b])
                    if (contact.dist < 0 and 8 not in categories and
                            any(kind in (2, 4) for kind in categories)):
                        raise ValueError(f"{action['name']}: {cell.geoms[a]} contacts {cell.geoms[b]}")
            previous = target


def joint_commands(cell, side, plan, cfg):
    """Resolve the whole plan before moving. Cartesian targets retain their original orientation."""
    TcpCycleExecutor.validate(plan)
    q = cell.d.qpos[cell.ik.q[side]].copy()
    start = tcp_pose(cell, side)
    compiled = []
    retime = cfg.get("cpu_simulation",False) and cfg.get("speed_profile","default") != "default"
    motion = cfg["motion"]
    for action in plan["actions"]:
        kind = action["kind"]
        stage = action["name"]
        initial = q.copy()
        segments = []
        if kind in ("move_joint", "move_joint_path"):
            for point in action.get("waypoints", [action]):
                target = np.deg2rad(point["joint_degrees"])
                limits = cell.ik.limits[side]
                if np.any((target < limits[:, 0]) | (target > limits[:, 1])):
                    raise ValueError("Joint target lies outside MuJoCo joint limits")
                speed = cfg.get("placement_joint_speed_deg_s", 20) if stage=="place" else motion["joint_speed_deg_s"]
                segments.append((target, max(.1, np.max(np.abs(q-target)) / np.deg2rad(speed))))
                q = target
                start = np.asarray(point["T_base_tcp"])
            if retime:
                if stage=="return_home":
                    speed = plan.get("return_home_joint_speed_deg_s") or motion["joint_speed_deg_s"]
                pieces = []
                for target,_ in segments:
                    pieces.append(sample_path([initial,target],speed,motion["joint_accel_deg_s2"]))
                    initial = target
                segments = ServoPath(np.concatenate(pieces))
        elif kind in ("move_linear", "move_joint_ik"):
            end = np.asarray(action["T_base_tcp"])
            delta = end[:3, 3] - start[:3, 3]
            delta_rotation = Rotation.from_matrix(end[:3, :3] @ start[:3, :3].T).as_rotvec()
            angle = np.linalg.norm(delta_rotation)
            length = np.linalg.norm(delta)
            steps = 1 if kind == "move_joint_ik" else max(1, math.ceil(max(length/.018, angle/.07)))
            speed = motion["linear_speed_m_s"]
            duration = max(length/speed, angle/.7, .06)
            for i in range(1, steps+1):
                t = i / steps
                rot = Rotation.from_rotvec(t*delta_rotation).as_matrix() @ start[:3, :3]
                q = cell.ik.solve(side, start[:3, 3]+t*delta, q, rotation=rot)
                if q is None:
                    raise ValueError("Unreachable simulated TCP on " + action["name"])
                segments.append((q, duration/steps))
            start = end
            if retime:
                joint_speed = motion["joint_speed_deg_s"]
                linear = None
                if kind=="move_linear":
                    speed = linear_speed_override(plan,stage) or speed
                    accel = linear_accel_override(plan,stage) or motion["linear_accel_m_s2"]
                    linear = (length,speed,accel)
                else:
                    joint_speed = plan.get("transfer_joint_speed_deg_s") or joint_speed
                points = [initial,*(target for target,_ in segments)]
                segments = ServoPath(sample_path(points,joint_speed,motion["joint_accel_deg_s2"],linear))
        elif kind not in ("gripper_open", "gripper_close", "wait_event"):
            raise ValueError("Unsupported actuator action: " + kind)
        compiled.append((action, segments))
    return compiled


def grasp_checkpoint(cell, side, key):
    """Passive measurement at a phase boundary, outside the motion controller."""
    contacts = cell.d.contact.geom
    per_pad = []
    for pad in cell.pad[side]:
        pairs = contacts[(contacts == pad).any(axis=1)]
        names = {cell.geoms[g].removesuffix("_solid") for g in pairs.ravel() if cell.types[g] == 8}
        per_pad.append(names)
    return dict(sim_s=float(cell.d.time), target_xyz_m=cell.d.body(key).xpos.copy().tolist(),
                tcp_xyz_m=cell.d.site(side+"_tcp").xpos.copy().tolist(),
                finger_positions_m=cell.d.qpos[cell.finger_q[side]].tolist(),
                finger_velocities_m_s=cell.d.qvel[cell.finger_v[side]].tolist(),
                both_pads=sorted(per_pad[0] & per_pad[1]),
                either_pad=sorted(per_pad[0] | per_pad[1]))


def jaws_at_rest(cell, side, target):
    return (np.max(np.abs(cell.d.qpos[cell.finger_q[side]]-target)) < .0015
            and np.max(np.abs(cell.d.qvel[cell.finger_v[side]])) < .005)


def empty_return(cell, side, cfg):
    """Plan a new empty-hand return from the completed lift and certify that path."""
    start = cell.d.ctrl[cell.acc[side]].copy()
    speed = cfg.get("return_home_joint_speed_deg_s") or cfg["motion"]["joint_speed_deg_s"]
    targets = sample_path([start,cell.home[side]],speed,cfg["motion"]["joint_accel_deg_s2"])
    branch = [({"name":"return_empty","kind":"move_joint"},ServoPath(targets))]
    check_path(cell,side,branch)
    return branch


def settle_at_place(cell, side):
    """Let the loaded wrist and jaws stop at the bin before opening them."""
    stable = 0
    for _ in range(round(1./CONTROL_DT)):
        cell.step()
        joint_error = cell.d.ctrl[cell.acc[side]]-cell.d.qpos[cell.ik.q[side]]
        still = (np.max(np.abs(joint_error)) < .025
                 and np.max(np.abs(cell.d.qvel[cell.ik.v[side]])) < .04
                 and np.max(np.abs(cell.d.qvel[cell.finger_v[side]])) < .008)
        stable = stable+1 if still else 0
        if stable >= 4:
            return True
    return False


def direct_carry(cell, side, action, taught, config, visible_points):
    """Try a shorter carry from the end of the lift, falling back to the taught path."""
    audit = dict(used="taught", taught_s=len(taught.targets)*CONTROL_DT)
    if visible_points is None:
        return taught, dict(audit, reason="No matching depth observation")
    start = cell.d.ctrl[cell.acc[side]].copy()
    end = taught.targets[-1]
    speed = config["placement_joint_speed_deg_s"]
    accel = config["motion"]["joint_accel_deg_s2"]
    targets = sample_path([start,end],speed,accel)
    audit["direct_s"] = len(targets)*CONTROL_DT
    if len(targets) >= len(taught.targets):
        return taught, dict(audit, reason="Taught path already as short")
    clearance = LoadClearance(cell,side,visible_points)
    candidate = ServoPath(targets)
    try:
        check_path(cell,side,[(action,candidate)],load_clearance=clearance)
    except ValueError as error:
        audit["direct_rejection"] = str(error)
    else:
        return candidate, dict(audit, used="direct", selected_s=audit["direct_s"])
    # Try continuous turns between the direct chord and the taught holding
    # waypoint. Every alternative has its own time scaling and collision test.
    via = action.get("waypoints",[])
    if len(via)==2:
        home = np.deg2rad(via[0]["joint_degrees"])
        chord = .5*(start+end)
        alternatives = [sample_path([start,chord+f*(home-chord),end],speed,accel)
                        for f in (.25,.5,.75,1.)]
        for curve in sorted(alternatives,key=len):
            if len(curve)>=len(taught.targets):
                break
            candidate = ServoPath(curve)
            try:
                check_path(cell,side,[(action,candidate)],load_clearance=clearance)
            except ValueError:
                continue
            return candidate,dict(audit,used="blended",selected_s=len(curve)*CONTROL_DT)
    return taught, dict(audit, reason="No shorter path passed the loaded clearance check")


def execute(cell, key, destination, commands, *, motion_config=None, visible_points=None):
    """Apply servo commands; simulator object state is used only for independent scoring."""
    side, index = destination[0], int(destination[1:])
    cell.key = key
    cell.item_geom = cell.m.geom(key + "_solid").id
    cell.start_z = float(cell.d.body(key).xpos[2])
    cell.both_count, cell.height = 0, 0.
    before = (cell.collisions.copy(), cell.unintended.copy())
    cell.first_contact = {}
    checkpoints = {}
    stage_durations = {}
    pending = deque(commands)
    closed_empty = False
    routed_empty = False
    return_rejection = None
    return_plan_wall_s = 0.
    release_settled = None
    carry_route = None
    try_direct = bool(motion_config and motion_config.get("cpu_carry_route")=="shortcut")
    cell.carry_contacts = {} if try_direct else None
    while pending:
        act,segments = pending.popleft()
        cell.stage = act["name"]
        started = float(cell.d.time)
        if try_direct and cell.stage=="place" and isinstance(segments,ServoPath):
            planned = time.perf_counter()
            segments,carry_route = direct_carry(cell,side,act,segments,motion_config,visible_points)
            carry_route["compute_wall_s"] = time.perf_counter()-planned
        if cell.stage=="release" and motion_config is not None:
            release_settled = settle_at_place(cell,side)
        if cell.stage in ("close_on_target", "release"):
            checkpoints["before_"+cell.stage] = grasp_checkpoint(cell, side, key)
        if isinstance(segments,ServoPath):
            for target in segments.targets:
                cell.d.ctrl[cell.acc[side]] = target
                cell.step()
        elif segments:
            for target, duration in segments:
                cell.move_joints(side, target, duration)
        elif act["kind"] == "gripper_close":
            cell.hold(.14)
            cell.grip(side, .002, .22)
            closed_empty = motion_config is not None and jaws_at_rest(cell,side,.002)
        elif act["kind"] == "gripper_open":
            cell.grip(side, .060, .18)
        elif act.get("event") == "release_confirmed":
            positions = [cell.d.joint(side + p + "_slide").qpos[0] for p in ("_neg", "_pos")]
            if min(positions) < .052:
                raise RuntimeError("Simulated gripper did not open at release")
        else:
            raise ValueError("Unsupported feedback event")
        if cell.stage in ("close_on_target", "lift", "release"):
            checkpoints["after_"+cell.stage] = grasp_checkpoint(cell, side, key)
        stage_durations[cell.stage] = stage_durations.get(cell.stage,0.)+float(cell.d.time)-started
        if cell.stage=="lift" and closed_empty and jaws_at_rest(cell,side,.002):
            # Only the two jaw encoders take this decision. Object identities
            # and contact samples remain exclusive to the referee.
            replan_start = time.perf_counter()
            try:
                branch = empty_return(cell,side,motion_config)
            except ValueError as exc:
                return_rejection = str(exc)
            else:
                pending = deque(branch)
                routed_empty = True
            return_plan_wall_s = time.perf_counter()-replan_start
    floor = cell.m.geom(f"{side}{index}_floor").id
    slow = 0
    started = float(cell.d.time)
    bx, by = bin_center(side,index)
    arriving_pos = cell.d.body(key).xpos
    in_bin = abs(arriving_pos[0]-bx)<.14 and abs(arriving_pos[1]-by)<.12 and arriving_pos[2]<BIN_RIM_Z
    # A quicker wrist return can finish while items in a shared bin are still
    # rocking. Keep the ten consecutive supported, low-speed samples mandatory.
    confirm_seconds = 4. if motion_config is not None and in_bin else 1.6
    for _ in range(0 if routed_empty else round(confirm_seconds/CONTROL_DT)):
        cell.step()
        speed = np.linalg.norm(cell.d.joint(key+"_free").qvel[:3])
        slow = slow+1 if speed < .04 and cell.resting_support(cell.item_geom, floor) else 0
        if slow >= 10:
            break
    stage_durations["verify_settled"] = float(cell.d.time)-started
    pos = cell.d.body(key).xpos.copy()
    _, _, _, shape, (sx, sy), h, _, _ = ITEMS[key]
    R = cell.d.geom_xmat[cell.item_geom].reshape(3, 3)
    extent = (sx*np.linalg.norm(R[:, :2], axis=1)+h*np.abs(R[:, 2]) if shape == "cylinder"
              else np.abs(R) @ np.array([sx, sy, h]))
    inside = bool(abs(pos[0]-bx)+extent[0] < .14 and abs(pos[1]-by)+extent[1] < .12 and pos[2]+extent[2] < BIN_RIM_Z)
    contacts = (cell.collisions-before[0]) + (cell.unintended-before[1])
    for pair,count in (cell.carry_contacts or {}).items():
        contacts[pair] += count
    cell.carry_contacts = None
    touched = sum(contacts.values())
    success = bool(inside and slow >= 10 and cell.both_count >= 3 and cell.height > .07 and not touched
                   and release_settled is not False)
    cell.key = ""
    onsets = [dict(pair=list(pair),first_sim_s=t) for pair,t in cell.first_contact.items()]
    cell.first_contact = None
    return dict(bin=destination, settled_inside=inside and slow>=10, support=cell.resting_support(cell.item_geom, floor),
                two_pad_contact_samples=cell.both_count, lift_m=cell.height, unexpected_contacts=touched,
                contact_pairs={"/".join(pair): count for pair, count in contacts.most_common()},
                checkpoints=checkpoints, first_contacts=onsets, stages_sim_s=stage_durations,
                post_close_route="empty_return" if routed_empty else "place",
                empty_return_rejection=return_rejection, empty_return_plan_wall_s=return_plan_wall_s,
                release_settled=release_settled, carry_route=carry_route, success=success)


def trial(profile, key, timeout, record_dir=None):
    import rclpy
    from action_msgs.msg import GoalStatus
    from rclpy.action import ActionClient
    from rclpy.qos import qos_profile_sensor_data
    from garbage_sorting.coordination.ros_nodes import configure_rgbd_transport
    from garbage_sorting_interfaces.action import ComputeGrasps
    from garbage_sorting_interfaces.msg import RGBDFrame

    cfg_root = profile / "configs"
    station = json.loads((profile/"simulation.json").read_text())
    if station.get("simulation_only") is not True or station["camera_serial"] != SERIAL:
        raise ValueError("Select a MuJoCo station profile")
    taxonomy = load_taxonomy(cfg_root/"inference/dual_arm_classes.example.json")
    owners = {row["id"]: row["arm"] for row in taxonomy}
    arm = owners[key]
    side = {"left": "L", "right": "R"}[arm]
    cfg = load_batch_settings(cfg_root/"planning"/f"{arm}_arm.tcp_cycle.local.json", arm)
    cell = Workcell(record=record_dir is not None)
    cell.reset(seed=42, jitter=0)
    cell.m.vis.quality.offsamples = 0
    setup_scene(cell, {key: ITEMS[key][-1]})
    configure_rgbd_transport()
    rclpy.init()
    node = rclpy.create_node("mujoco_phase2_single_pick")
    try:
        client = ActionClient(node, ComputeGrasps, "/perception/compute_grasps")
        publisher = node.create_publisher(RGBDFrame, TOPIC, qos_profile_sensor_data)
        if not client.wait_for_server(timeout_sec=timeout):
            raise TimeoutError("Original perception action is unavailable in this ROS domain")
        with SimRgbdCamera(cell.m, stream_id=uuid4().hex) as camera:
            sent = set()
            def publish_frame():
                cell.hold(.12)
                stamp = node.get_clock().now().to_msg()
                frame = to_dataset_frame(*camera.capture(cell.d))
                sent.add(frame.metadata["observation_id"])
                publisher.publish(message_for(frame, stamp))
                return frame.metadata["observation_id"]

            timer = node.create_timer(.15, publish_frame)
            def wait(future, deadline):
                while not future.done() and time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=.1)
                if not future.done():
                    raise TimeoutError("Timed out waiting for original perception")
                return future.result()

            reports = []
            rejected = []
            resume = ""
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                goal = ComputeGrasps.Goal(class_ids=[key], resume_observation_id=resume)
                handle = wait(client.send_goal_async(goal), deadline)
                if not handle.accepted:
                    raise RuntimeError("Original perception server rejected the goal")
                reply = wait(handle.get_result_async(), deadline)
                result = reply.result
                if reply.status != GoalStatus.STATUS_SUCCEEDED or not result.success:
                    raise RuntimeError(result.message)
                if result.observation_id not in sent or (resume and result.observation_id != resume):
                    raise RuntimeError("Returned observation does not belong to this simulated capture")
                for item in result.candidates:
                    if (item.observation_id != result.observation_id or item.camera_serial != SERIAL or
                            item.class_id != key or item.camera_grasp.header != result.capture_header):
                        raise ValueError("Candidate provenance differs from requested frame or class")
                reports.append(dict(observation_id=result.observation_id, candidates=len(result.candidates),
                                    timings={t.stage: t.duration_s for t in result.timings}))
                if result.candidates:
                    plans = iter_candidate_plans(arm, cfg, owners, result.candidates,
                            now_ns=node.get_clock().now().nanoseconds, current_tcp=tcp_pose(cell, side))
                    for plan in plans:
                        try:
                            commands = joint_commands(cell, side, plan, cfg)
                            check_path(cell, side, commands)
                        except ValueError as error:
                            if len(rejected) < 32:
                                rejected.append(dict(id=plan["selected_candidate"]["candidate_id"],
                                                     reason=str(error)))
                            continue
                        timer.cancel()
                        score = execute(cell, key, station["routes"][key], commands)
                        after = publish_frame()
                        if record_dir is not None:
                            cell.trace.append(dict(item=key, **score))
                            cell.completed = int(score["success"])
                            cell.stage = "ready"
                            cell.hold(.24)
                            cell.save(record_dir)
                        return dict(source="ComputeGrasps ROS action and original iter_candidate_plans", searches=reports,
                                    selected_candidate=plan["selected_candidate"]["candidate_id"],
                                    post_motion_frame=after, rejected=rejected,
                                    simulated_execution=score)
                if result.search_complete:
                    return dict(searches=reports, rejected=rejected, simulated_execution=None,
                                reason="No executable original candidate")
                resume = result.observation_id
            raise TimeoutError("Reached the time limit during same-frame continuation")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--target", default="cardboard_box", choices=list(ITEMS))
    parser.add_argument("--timeout", type=float, default=180.)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--record-dir", type=Path, help="Save the simulated joint trajectory for playback")
    opts = parser.parse_args()
    if opts.timeout <= 0:
        parser.error("--timeout must be positive")
    report = trial(opts.profile, opts.target, opts.timeout, opts.record_dir)
    opts.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if (report.get("simulated_execution") or {}).get("success") else 1)
