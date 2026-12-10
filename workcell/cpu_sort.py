"""Run the phase-II sorting cycle from RGB-D on a CPU and score it in MuJoCo."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data

from garbage_sorting.control.tcp_cycle import apply_transfer_motion
from garbage_sorting.control.speed_profiles import apply_speed_profile
from garbage_sorting.coordination.arm_planning import iter_candidate_plans
from garbage_sorting.coordination.config import load_batch_settings, load_taxonomy
from garbage_sorting.coordination.ros_nodes import configure_rgbd_transport
from garbage_sorting_interfaces.action import ComputeGrasps
from garbage_sorting_interfaces.msg import RGBDFrame
from cpu_perception_node import ACTION, serve
from cpu_fixture_model import TRAY_SPEED_M_S, TRAY_TRAVEL_M, load_workcell
from cpu_scenes import Placement, arrange, challenge_scenes
from cpu_vision import BACKEND
from layout import BIN_RIM_Z, ITEMS, ROOT, bin_center
from phase2_camera import SERIAL, TOPIC, message_for, to_dataset_frame
from phase2_cycle import check_path, execute, joint_commands, tcp_pose
from phase2_station import generate
from sim_camera import SimRgbdCamera
from sim_carry import observed_foreground
from simulate import Workcell


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def scenes(seed=20261209):
    demo = {"cardboard_box":(-.162, -.106, .31), "beverage_can":(.157, -.249, -.42)}
    nominal = {key:(*spec[-1], (-1)**i*.16) for i, (key, spec) in enumerate(ITEMS.items())}
    rng = np.random.default_rng(seed)
    shuffled = {}
    for side in ("L", "R"):
        keys = [k for k in nominal if ITEMS[k][1] == side]
        for key, slot in zip(keys, rng.permutation(keys)):
            xy = nominal[slot][:2] + rng.uniform(-.018,.018,2)
            shuffled[key] = (float(xy[0]), float(xy[1]), float(rng.uniform(-1.2,1.2)))
    return {"demo":demo, "empty":{}, **{key:{key:pos} for key,pos in nominal.items()},
            "mixed_eight":nominal, "random":shuffled}


class CameraClient:
    def __init__(self, node, timeout, *, carry_route="taught"):
        self.node, self.timeout = node, timeout
        self.background_mm = None
        if carry_route=="shortcut":
            with np.load(ROOT/"cpu_assets/reference_features.npz",allow_pickle=False) as reference:
                self.background_mm = reference["background_mm"]
        self.action = ActionClient(node, ComputeGrasps, ACTION)
        self.publisher = node.create_publisher(RGBDFrame, TOPIC, qos_profile_sensor_data)
        if not self.action.wait_for_server(timeout_sec=timeout):
            raise TimeoutError("CPU ComputeGrasps server did not appear in the local ROS domain")

    def wait(self, future, deadline):
        while not future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=.05)
        if not future.done():
            raise TimeoutError("Timed out waiting for CPU perception")
        return future.result()

    def observe(self, cell, camera):
        sent = {}
        def publish():
            cell.hold(.08)
            stamp = self.node.get_clock().now().to_msg()
            frame = to_dataset_frame(*camera.capture(cell.d))
            # Only the scoring process retains body positions. The ROS message
            # contains camera pixels, depth, intrinsics, timestamp and camera ID.
            capture = dict(sim_s=float(cell.d.time),
                    referee_xyz_m={k:cell.d.body(k).xpos.copy().tolist() for k in ITEMS
                                   if abs(cell.d.body(k).xpos[0]) < 1.1})
            if self.background_mm is not None:
                capture["visible_points"] = observed_foreground(frame,self.background_mm)
            sent[frame.metadata["observation_id"]] = capture
            self.publisher.publish(message_for(frame, stamp))
        timer = self.node.create_timer(.25, publish)
        def feedback(msg):
            if msg.feedback.stage == "processing":
                timer.cancel()
        try:
            deadline = time.monotonic()+self.timeout
            goal = ComputeGrasps.Goal(class_ids=[], resume_observation_id="")
            handle = self.wait(self.action.send_goal_async(goal, feedback_callback=feedback), deadline)
            if not handle.accepted:
                raise RuntimeError("The local server declined the new observation")
            reply = self.wait(handle.get_result_async(), deadline)
        finally:
            self.node.destroy_timer(timer)
        result = reply.result
        if reply.status != GoalStatus.STATUS_SUCCEEDED or not result.success:
            raise RuntimeError(result.message)
        if not result.search_complete or result.observation_id not in sent:
            raise ValueError("The completed observation does not match a newly published camera frame")
        for item in result.candidates:
            if (item.camera_serial != SERIAL or item.observation_id != result.observation_id
                    or item.camera_grasp.header != result.capture_header
                    or item.backend != BACKEND or not item.inference_executed):
                raise ValueError("Pose, backend or camera does not match the CPU observation")
        return result, sent[result.observation_id]


def bin_contents(cell, *, require_settled=True):
    """Locate bodies below the bin rims. A confirmed arrival also needs slow, supported motion."""
    result = {}
    for key in ITEMS:
        xyz = cell.d.body(key).xpos
        if xyz[2] >= BIN_RIM_Z or (require_settled and np.linalg.norm(cell.d.joint(key+"_free").qvel[:3]) >= .04):
            continue
        for side in ("L", "R"):
            for index in (1, 2, 3):
                bx, by = bin_center(side, index)
                if abs(xyz[0]-bx) < .14 and abs(xyz[1]-by) < .12:
                    floor = cell.m.geom(f"{side}{index}_floor").id
                    if not require_settled or cell.resting_support(cell.m.geom(key+"_solid").id, floor):
                        result[key] = side+str(index)
    return result


def find_plan(result, cell, configs, owners, now, arm_order, rejected, speed_profile, timings):
    # The joint transfer can reach the above-pick pose with its final orientation in one move.
    modes = ("", "joint") if speed_profile=="default" else ("joint", "")
    for mode in modes:
        choice = try_transfer(result, cell, configs, owners, now, arm_order, rejected, mode, speed_profile, timings)
        if choice is not None:
            return choice
    return None


def try_transfer(result, cell, configs, owners, now, arm_order, rejected, mode, speed_profile, timings):
    for arm in arm_order:
        side = {"left":"L", "right":"R"}[arm]
        items = [c for c in result.candidates if c.assigned_arm == arm]
        if not items:
            continue
        cfg = apply_speed_profile(apply_transfer_motion(configs[arm], mode), speed_profile)
        planner_rejections = []
        for plan in iter_candidate_plans(arm, cfg, owners, items, now_ns=now,
                        current_tcp=tcp_pose(cell, side), rejected=planner_rejections):
            if plan["grasp_backend"] != BACKEND:
                raise ValueError("Planner lost the CPU grasp provenance")
            try:
                commands = joint_commands(cell, side, plan, cfg)
                started = time.perf_counter()
                try:
                    check_path(cell, side, commands)
                finally:
                    timings["path_check_wall_s"] += time.perf_counter()-started
            except ValueError as error:
                rejected.append(dict(arm=arm, mode=plan["transfer_motion"], class_id=plan["target"]["class_id"],
                        candidate_id=plan["selected_candidate"]["candidate_id"], reason=str(error)))
                continue
            return plan, commands, cfg
        rejected.extend(dict(arm=arm, mode=cfg.get("transfer_motion", "linear"), class_id=x.get("target",{}).get("class_id"),
                        candidate_id=x.get("candidate_id"), reason=x["reason"]) for x in planner_rejections)
    return None


def failure_reasons(key, destination, score, arrived):
    reasons = []
    if any(item != key for item in arrived):
        reasons.append("other_item_arrived")
    if score["two_pad_contact_samples"] < 3:
        reasons.append("no_stable_two_pad_contact")
    if score["lift_m"] <= .07:
        reasons.append("insufficient_lift")
    marks = score["checkpoints"]
    if ("before_release" in marks and key in marks["after_lift"]["both_pads"]
            and key not in marks["before_release"]["both_pads"]):
        if arrived.get(key) != destination:
            reasons.append("lost_before_release")
    if not score["settled_inside"] or arrived.get(key) != destination:
        reasons.append("no_new_stable_arrival")
    if score["unexpected_contacts"]:
        reasons.append("unexpected_contact")
    if score.get("release_settled") is False:
        reasons.append("unsettled_before_release")
    return reasons


def run_table(name, placements, client, configs, owners, routes, out, record, limit, speed_profile):
    variant = "moving_tray" if name=="moving_tray" else "standard"
    cell = Workcell(record=False, model=load_workcell(variant))
    cell.reset(seed=493, jitter=0)
    cell.m.vis.quality.offsamples = 0
    arrange(cell, placements)
    if variant == "moving_tray":
        cell.d.ctrl[cell.m.actuator("feed_speed").id] = TRAY_SPEED_M_S
    cell.record = record
    arm_order = ["left", "right"]
    observations, actions = [], []
    cell.hold(.18)
    with SimRgbdCamera(cell.m, software=True) as camera:
        renderer = camera.renderer.renderer_name
        task_started = time.perf_counter()
        for _ in range(limit+1):
            cell.stage = "observe"
            observe_started = time.perf_counter()
            res, capture = client.observe(cell, camera)
            observe_wall_s = time.perf_counter()-observe_started
            audit = json.loads((out/"observations"/(res.observation_id+".json")).read_text())
            row = dict(observation_id=res.observation_id, requested_class_ids=[],
                       capture_sim_s=capture["sim_s"],
                       mask_instances=[dict(class_id=obj["class_id"], grasp_count=len(obj["grasps"]))
                                       for obj in audit["objects"]],
                       detected=sorted(set(c.class_id for c in res.candidates)),
                       candidate_count=len(res.candidates), timings={t.stage:t.duration_s for t in res.timings},
                       rejected=[])
            row["timings"]["observation_wall_s"] = observe_wall_s
            observations.append(row)
            if not res.candidates:
                stop = "no_visual_candidates"
                break
            if len(actions) >= limit:
                stop = "action_limit"
                break
            timings = row["timings"]
            timings["path_check_wall_s"] = 0.
            ik_start, calls = cell.ik.solve_wall_s, cell.ik.solve_calls
            plan_started = time.perf_counter()
            choice = find_plan(res, cell, configs, owners, client.node.get_clock().now().nanoseconds,
                               arm_order, row["rejected"], speed_profile, timings)
            timings.update(plan_wall_s=time.perf_counter()-plan_started,
                           ik_wall_s=cell.ik.solve_wall_s-ik_start,ik_calls=cell.ik.solve_calls-calls)
            if choice is None:
                stop = "no_collision_free_path"
                break
            plan, commands, motion_cfg = choice
            predicted = plan["target"]["class_id"]
            destination = routes[predicted]
            # A stack can rock in an occupied bin. When it settles again it
            # has not entered that bin a second time during the next pick.
            old_bins = bin_contents(cell,require_settled=False)
            started = float(cell.d.time)
            execute_started = time.perf_counter()
            score = execute(cell, predicted, destination, commands,
                            motion_config=motion_cfg if speed_profile!="default" else None,
                            visible_points=capture.get("visible_points"))
            execute_wall_s = time.perf_counter()-execute_started
            new_bins = bin_contents(cell)
            arrived = {k:v for k,v in new_bins.items() if old_bins.get(k) != v}
            success = score["success"] and arrived == {predicted:destination}
            action = dict(observation_id=res.observation_id, prediction=predicted, destination=destination,
                          start_sim_s=started, end_sim_s=float(cell.d.time),
                          execute_wall_s=execute_wall_s,
                          referee_target_at_capture_m=capture["referee_xyz_m"].get(predicted),
                          candidate_id=plan["selected_candidate"]["candidate_id"], backend=plan["grasp_backend"],
                          transfer_motion=plan["transfer_motion"],
                          camera_grasp=plan["selected_candidate"], actual_arrivals=arrived,
                          physics=score, verified_success=success,
                          failure_reasons=failure_reasons(predicted, destination, score, arrived))
            actions.append(action)
            cell.trace.append(dict(item=predicted, **score))
            cell.completed += int(success)
            # Give the other arm first choice on the next fresh observation.
            used = owners[predicted]
            arm_order = [a for a in arm_order if a != used] + [used]
        task_wall_s = time.perf_counter()-task_started
        cell.stage = "finished"
        cell.hold(1.5 if any(isinstance(p, Placement) for p in placements.values()) else .32)
    if record:
        cell.save(out/"replays"/name)
    bins = bin_contents(cell)
    passed_keys = {a["prediction"] for a in actions if a["verified_success"]}
    outstanding = sorted(k for k in placements if k not in passed_keys or bins.get(k) != routes[k])
    table = cell.d.geom("table_top").xpos
    half = cell.m.geom("table_top").size
    on_table = sorted(k for k in placements if np.all(np.abs(cell.d.body(k).xpos[:2]-table[:2])<=half[:2])
                      and cell.d.body(k).xpos[2]>=table[2]+half[2]-.002)
    fixture = (dict(fixture_poses={k:asdict(p) for k,p in placements.items()})
               if any(isinstance(p, Placement) for p in placements.values())
               else dict(fixture_xy_yaw_m_rad=placements))
    if variant == "moving_tray":
        fixture["tray"] = dict(command_m_s=TRAY_SPEED_M_S, travel_limit_m=TRAY_TRAVEL_M,
                              final_travel_m=float(cell.d.joint("feed_slide").qpos[0]))
    return dict(scene=name, fixture_model=variant, renderer=renderer, observations=observations, actions=actions,
                speed_profile=speed_profile, carry_route=configs["left"].get("cpu_carry_route","taught"),
                task_wall_s=task_wall_s,
                first_to_final_capture_sim_s=observations[-1]["capture_sim_s"]-observations[0]["capture_sim_s"],
                **fixture, attempt_limit=limit, referee_left_on_table=on_table,
                referee_correct_bins=sorted(k for k in placements if bins.get(k)==routes[k]),
                referee_expected=sorted(placements), referee_final_bins=bins, outstanding=outstanding,
                stop=stop, passed=(not outstanding and all(a["verified_success"] for a in actions)
                                   and stop=="no_visual_candidates"))


def run(opts):
    carry_route = getattr(opts,"carry_route","taught")
    out = opts.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    audit_dir = out/"observations"
    audit_dir.mkdir()
    profile = out/"station"
    generate(Path(os.environ["PHASE2_CHECKOUT"]), profile, cpu_gripper=True)
    os.environ["GARBAGE_SORTING_ROOT"] = str(profile)
    configure_rgbd_transport()
    routes = json.loads((profile/"simulation.json").read_text())["routes"]
    directory = profile/"configs"
    owners = {r["id"]:r["arm"] for r in load_taxonomy(directory/"inference/dual_arm_classes.example.json")}
    configs = {}
    for arm in ("left", "right"):
        cfg = load_batch_settings(directory/"planning"/f"{arm}_arm.tcp_cycle.local.json", arm)
        cfg["cpu_simulation"] = True
        cfg["cpu_carry_route"] = carry_route
        configs[arm] = cfg
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=serve, args=(child, profile, ROOT/"cpu_assets/reference_features.npz", audit_dir))
    worker.start()
    child.close()
    node = None
    report = dict(model="MobileSAM TinyViT", grasp_estimator="RGB-D parallel-jaw geometry",
                  ros_action=ACTION, ros_topic=TOPIC, random_seed=opts.seed, trials=[])
    try:
        if not parent.poll(90):
            raise TimeoutError("CPU perception did not start")
        report.update(parent.recv())
        rclpy.init()
        node = rclpy.create_node("mujoco_cpu_sorting")
        client = CameraClient(node, opts.timeout, carry_route=carry_route)
        standard = scenes(opts.seed)
        difficult = challenge_scenes()
        fixtures = {**standard, **difficult}
        names = (list(standard) if opts.scene=="suite" else
                 list(difficult) if opts.scene=="challenge" else [opts.scene])
        for name in names:
            limit = opts.max_actions or (4 if name in difficult else 10)
            item = run_table(name, fixtures[name], client, configs, owners, routes, out,
                             opts.record and (name=="demo" or opts.scene!="suite"), limit, opts.speed_profile)
            report["trials"].append(item)
            write_json(out/"results.json", report)
            print(f"{name} | {item['stop']} | correct bins {len(item['referee_correct_bins'])}/{len(item['referee_expected'])} "
                  f"items | passed {sum(a['verified_success'] for a in item['actions'])}/{len(item['actions'])} "
                  f"attempts | trial passed: {item['passed']}", flush=True)
        if opts.record and opts.video:
            from cpu_replay import encode, join_trials
            if opts.scene == "challenge":
                for name in names:
                    print(encode(out, name, output=out/"replays"/name/"replay.mp4"), flush=True)
                print(join_trials(out,names,out/"replay.mp4"),flush=True)
            else:
                print(encode(out, "demo" if opts.scene=="suite" else opts.scene), flush=True)
        return all(t["passed"] for t in report["trials"])
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        write_json(out/"results.json", report)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        try:
            parent.send("stop")
        except (BrokenPipeError, EOFError, OSError):
            pass
        parent.close()
        worker.join(8)
        if worker.is_alive():
            worker.terminate()
            worker.join()
        print(f"Results: {out/'results.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=[*scenes(), *challenge_scenes(), "suite", "challenge"], default="demo")
    parser.add_argument("--seed", type=int, default=20261209,
                        help="Shuffle the eight items among their arm's slots, with position and yaw jitter")
    parser.add_argument("--speed-profile", choices=("default","fast","ultra_fast"), default="ultra_fast",
                        help="Phase-II motion profile used by the CPU simulator")
    parser.add_argument("--carry-route",choices=("taught","shortcut"),default="taught",
                        help="For retimed CPU motion, try a direct carry after lift when the load has clearance")
    parser.add_argument("--out", type=Path, default=ROOT/"cpu_runs"/datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    parser.add_argument("--record", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-actions", type=int, help="Maximum attempts per scene (10 standard, 4 challenge)")
    parser.add_argument("--timeout", type=float, default=40.)
    opts = parser.parse_args()
    if opts.carry_route=="shortcut" and opts.speed_profile=="default":
        parser.error("--carry-route shortcut requires the fast or ultra_fast simulation profile")
    if (opts.max_actions is not None and opts.max_actions < 1) or opts.timeout <= 0:
        parser.error("Action limit and timeout must be positive")
    raise SystemExit(0 if run(opts) else 1)
