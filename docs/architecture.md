# Architecture

| Component | Physical workcell | CPU simulation |
| --- | --- | --- |
| Camera | RealSense RGB-D | MuJoCo RGB-D, 640 × 480 |
| Perception | SAM 3.1 and AnyGrasp | MobileSAM TinyViT and geometric parallel-jaw grasps |
| Motion | ROS 2 Humble sorting planner | Same planner for eight items, local waypoint IK for the single box |
| Actuation | DUCO GCR5-910 arms and CTAG2F120S grippers | DUCO arm geometry and simulated parallel jaws |

Depth relative to the empty table identifies foreground regions for MobileSAM. Colour and dimensions inside each mask are matched against 48 labelled samples. The grasp estimator fits a rectangle to the upper part of the object's point cloud. Its narrow axis gives a candidate closing direction. For nearly round objects, the estimator uses the gripper's resting orientation. It rejects poses whose open fingers would hit the table. [Perception](../workcell/cpu_vision.py)

The planner selects an arm and bin from the object class and transforms the grasp into robot coordinates. The joint controller updates at 50 Hz. MuJoCo advances at 500 Hz. After release, the scorer checks which object settled in which bin. The next attempt starts with a fresh camera frame. [Motion](../workcell/phase2_cycle.py) · [Scoring](../workcell/cpu_sort.py)

Bags and fabric are modelled as rigid bodies. A robot plugin for a coding agent could expose the same camera and motion operations on hardware after camera and tool calibration.
