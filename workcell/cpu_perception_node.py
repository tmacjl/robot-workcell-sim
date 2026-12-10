"""ROS 2 action server. The only dynamic input to perception is the RGBDFrame topic."""
import json
import threading
import time

import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation

from garbage_sorting.coordination.ros_nodes import unpack_frame
from garbage_sorting_interfaces.action import ComputeGrasps
from garbage_sorting_interfaces.msg import GraspCandidate, RGBDFrame, StageTiming
from cpu_vision import BACKEND, CpuVision
from phase2_camera import OPTICAL_FRAME, SERIAL, TOPIC

ACTION = "/perception/compute_grasps"


class CpuPerceptionNode(Node):
    def __init__(self, profile, references, audit_dir):
        super().__init__("mobilesam_cpu_perception")
        self.vision = CpuVision.from_profile(profile, references)
        self.audit_dir = audit_dir
        self.condition = threading.Condition()
        self.lock = threading.Lock()
        self.last = None
        self.stop = threading.Event()
        group = ReentrantCallbackGroup()
        self.subscription = self.create_subscription(RGBDFrame, TOPIC, self.receive,
                                                      qos_profile_sensor_data, callback_group=group)
        self.server = ActionServer(self, ComputeGrasps, ACTION, self.compute, goal_callback=self.accept,
                cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=group)

    def receive(self, msg):
        if msg.camera_serial == SERIAL and msg.header.frame_id == OPTICAL_FRAME:
            with self.condition:
                self.last = msg
                self.condition.notify_all()

    def accept(self, req):
        if req.resume_observation_id or not set(req.class_ids) <= self.vision.routes.keys():
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT if self.lock.acquire(blocking=False) else GoalResponse.REJECT

    def compute(self, handle):
        response = ComputeGrasps.Result()
        try:
            requested = self.get_clock().now().nanoseconds
            handle.publish_feedback(ComputeGrasps.Feedback(stage="waiting_for_fresh_frame"))
            deadline = time.monotonic()+12.
            with self.condition:
                while not self.stop.is_set() and not handle.is_cancel_requested:
                    if self.last is not None:
                        stamp = self.last.header.stamp
                        if stamp.sec*10**9+stamp.nanosec >= requested:
                            msg = self.last
                            break
                    if time.monotonic() >= deadline:
                        raise TimeoutError("No fresh virtual camera frame")
                    self.condition.wait(.05)
                else:
                    raise InterruptedError("CPU perception interrupted")
            handle.publish_feedback(ComputeGrasps.Feedback(stage="processing"))
            frame = unpack_frame(msg)
            audit = self.vision.infer(frame, msg.observation_id, handle.request.class_ids,
                                      overlay=self.audit_dir/(msg.observation_id+".png"))
            response.observation_id, response.capture_header = msg.observation_id, msg.header
            response.search_complete = True
            for obj in audit["objects"]:
                for g in obj["grasps"]:
                    item = GraspCandidate()
                    item.observation_id, item.camera_serial = msg.observation_id, msg.camera_serial
                    item.class_id, item.assigned_arm = obj["class_id"], obj["arm"]
                    item.backend, item.inference_executed = BACKEND, True
                    item.instance_id, item.candidate_id = obj["instance_id"], g["candidate_id"]
                    item.camera_grasp.header = msg.header
                    p = item.camera_grasp.pose
                    p.position.x, p.position.y, p.position.z = map(float, g["translation_m"])
                    quat = Rotation.from_matrix(np.asarray(g["rotation_matrix"])).as_quat()
                    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, quat)
                    item.score, item.width_m, item.depth_m = g["score"], g["width_m"], g["depth_m"]
                    response.candidates.append(item)
            response.timings = [StageTiming(stage=k, duration_s=float(v)) for k,v in audit["timings"].items()]
            (self.audit_dir/(msg.observation_id+".json")).write_text(json.dumps(audit, indent=2)+"\n")
            if handle.is_cancel_requested:
                raise InterruptedError("Goal cancelled")
            response.success = True
            response.message = "MobileSAM CPU masks, appearance classification and RGB-D geometry"
            handle.succeed()
        except Exception as exc:
            response.success, response.message = False, str(exc)
            response.candidates = []
            if handle.is_cancel_requested:
                handle.canceled()
            else:
                handle.abort()
        finally:
            self.lock.release()
        return response


def serve(pipe, profile, references, audit_dir):
    rclpy.init()
    node = CpuPerceptionNode(profile, references, audit_dir)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin)
    thread.start()
    try:
        pipe.send(dict(device=node.vision.segmenter.device, backend=BACKEND))
        pipe.recv()
    finally:
        node.stop.set()
        executor.shutdown()
        thread.join(timeout=4)
        node.server.destroy()
        node.destroy_node()
        rclpy.shutdown()
