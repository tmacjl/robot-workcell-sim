# Benchmarks

A pick passes when both pads grip the object, it rises more than 7 cm, and it settles in the assigned bin without unintended contact. The scorer requires ten consecutive control ticks with support and a speed below 4 cm/s. A trial must pass every attempt and sort every item. [Scoring](../workcell/phase2_cycle.py)

| Vision run | Items in correct bins | Attempts passed | Simulation seconds |
| --- | ---: | ---: | ---: |
| [Eight items, taught route](../benchmarks/online/taught/results.json) | 8/8 | 8/8 | 93.64 |
| [Same layout, shorter carry](../benchmarks/online/mixed-eight/results.json) | 8/8 | 8/8 | 86.72 |
| [Random layout, seed 20261209](../benchmarks/online/random-20261209/results.json) | 8/8 | 8/8 | 84.00 |
| [Random layout, seed 20261210](../benchmarks/online/random-20261210/results.json) | 8/8 | 8/8 | 85.60 |
| [Moving tray](../benchmarks/online/moving-tray/results.json) | 1/1 | 1/2 | 17.16 |
| [Tight jaw clearance](../benchmarks/online/jaw-clearance/results.json) | 2/3 | 1/2 | 21.40 |

Timing starts at the first camera frame and ends at the final inspection. In the 86.72 s run, opening and closing the jaws took 28.06 simulation seconds. Median inverse kinematics time was 6.4 ms on the host.

On the moving tray, the can reached R3 on the second attempt. In the tight layout, the box reached L1 but the fingers struck two neighbouring objects. The scorer marked that pick as failed.

With fixed grasps, both arms could move at once. Shortening the carry route reduced the run from 67.62 to 60.62 simulation seconds. Both runs sorted all eight items with zero unexpected contacts. [Control recordings](../benchmarks/parallel) · [Parallel replay](../media/parallel-1x.mp4)
