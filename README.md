# Robot Workcell Sim

Two DUCO GCR5-910 arms sort eight types of dry waste into six bins in MuJoCo. MobileSAM segments the camera image. Depth points inside each mask determine the grasp pose and jaw opening.

![Sorting cell, RGB-D camera view and the mask used to pick a glass jar](media/workcell.jpg)

[Eight-item sort](media/online-1x.mp4) · [Miss and retry](media/moving-tray-1x.mp4)

## Run

The single-box CPU demo requires an Apple silicon Mac, Git, Make and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
git clone https://github.com/tmacjl/robot-workcell-sim.git
cd robot-workcell-sim
make demo
```

A successful pick prints `cardboard_box -> L1; passed=True`. The output directory contains `replay.mp4` and `results.json`.

The eight-item run requires a local checkout of the [private ROS 2 planner at `de9d834`](https://github.com/ChenyuanLiu92/auto-garbage-sorting/commit/de9d834f8fea3721b1e13d21a1b659740030168a).

```sh
PHASE2_REPO=/path/to/auto-garbage-sorting make online
```

Use `make verify` to check the recorded runs.

[Architecture](docs/architecture.md) · [Runbook](docs/runbook.md) · [Benchmarks](docs/validation.md) · [Third-party sources](THIRD_PARTY_NOTICES.md)
