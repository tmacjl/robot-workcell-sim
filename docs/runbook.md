# Runbook

## Single box

The first run downloads a 40 MB MobileSAM checkpoint. To use a local copy, set `MOBILE_SAM_CHECKPOINT` to its path. After the [initial run](../README.md#run), change the seed to vary the box position and orientation.

```sh
uv run --locked --extra demo python workcell/standalone.py --seed 7
```

## Moving tray

Set `PHASE2_REPO` to the [planner revision used by the eight-item run](https://github.com/ChenyuanLiu92/auto-garbage-sorting/commit/de9d834f8fea3721b1e13d21a1b659740030168a). On first use, the launcher builds the ROS 2 interfaces and installs the pinned CPU environment.

```sh
export PHASE2_REPO=/path/to/auto-garbage-sorting
make tray
```

The tray moves at 4 cm/s. The first grasp misses and the second places the can in R3. The command saves the run and exits with a failure status because one attempt failed.

Each ROS 2 run prints its output directory. In `replay.mp4`, the middle panel shows the current camera view. The right panel holds the frame used to plan the grasp. Match the attempt's `observation_id` in `results.json` to its image in `observations/`.

## Verification

`make verify` checks six stored vision reports and runs two recorded control sequences through MuJoCo. It checks the resulting motion, contacts and bin placements. [Benchmark records](validation.md)
