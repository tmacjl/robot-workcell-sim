# Robot Workcell Sim

一个在 Apple Silicon Mac 上运行的机器人仿真工位。以双臂干垃圾分拣为例，把真实机器人应用中的 RGB-D 感知、抓姿计算和动作规划接到 MuJoCo。机械臂抓空时，物体会留在台上，下一次决策要从新拍的相机图像开始。

[![工位实录。左为双臂全景，中为工位相机的彩色和深度图，右为最近一次用于抓取的分割。](media/workcell.jpg)](media/online-1x.mp4)

[八件逐件分拣 · 1× 原速](media/online-1x.mp4) · [移动托盘 · 首抓夹空与复抓](media/moving-tray-1x.mp4) · [双臂并行 · 固定抓姿](media/parallel-1x.mp4)

## 快速开始

**第一次运行，建议抓一只纸盒。** 准备 Apple Silicon Mac、Git、Make 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。macOS 命令行开发工具提供 Git 和 Make，已装 Homebrew 的机器可用 `brew install uv` 安装 uv。首次运行需要联网下载锁定的依赖和约 40 MB 的 MobileSAM 权重。这个示例只需本仓的读取权限，计算在本机 CPU 上完成。

```bash
git clone https://github.com/tmacjl/robot-workcell-sim.git
cd robot-workcell-sim
make demo
```

已经打开本仓的终端可直接执行 `make demo`。程序现场渲染相机图像、分割纸盒、计算抓姿，用逆运动学生成动作，再根据双指接触和桶内支撑判定结果。默认种子为 42，预期终端显示 **`cardboard_box -> L1; passed=True`** 和本次输出目录。

| 打开本次 `runs/demo-…/` 下的文件 | 可以看到什么 |
| --- | --- |
| `replay.mp4` | 刚刚计算出的抓取过程，工位全景和相机同屏，按 1× 仿真时间播放 |
| `before.png`、`after.png` | 同一台相机在抓取前后看到的画面，以及现场计算的掩码 |
| `results.json` | 识别类别、候选抓姿、所选位姿、实际抬升量、桶底支撑和整轮结果 |

## 完整八件实验

两台 DUCO GCR5-910 共用取料台，管理八类物料和六个桶位。这条路径接入 ROS 2 Humble 和原有分拣规划器。需要规划器固定提交 `de9d834` 的已授权源码目录，首次还会准备 Pixi 环境。[规划器版本](https://github.com/ChenyuanLiu92/auto-garbage-sorting/commit/de9d834f8fea3721b1e13d21a1b659740030168a)

```bash
export PHASE2_REPO="/absolute/path/to/auto-garbage-sorting"
make online
```

把路径换成你的本地检出目录。结果写到终端打印的 `workcell/cpu_runs/<本次运行>/`。打开 `replay.mp4` 可以同时看双臂动作、当前机位 RGB/深度和最近一次实际用于规划的分割。固定八件基准用了九次观测，八件均正确入桶。运行 `make tray` 可复现移动托盘上的首抓失败。该场景预期返回非零退出状态，完整录像与结果仍会保存。

## 有哪些结果可以复核

| 实验 | 记录结果 | 它验证什么 |
| --- | --- | --- |
| 同一八件摆位，逐件视觉 | 原示教路线 93.64 秒，短路线 86.72 秒。两组均 8/8 件入对桶 | 同一批次缩短 7.4%。四次直达，另四次为避开桶沿使用圆滑过渡 |
| 移动托盘，4 cm/s | 17.16 秒，最终 1/1 件入对桶，动作通过 1/2 次 | 首次夹空后重新拍照，第二次把罐送入 R3，整轮记录为失败 |
| 固定抓姿，双臂并行 | 67.62 → 60.62 秒，两组均 8/8 件入对桶 | 固定起始状态和抓姿，只改变持物路线，按 2 ms 步长检查物理接触 |

表中在线数据来自随仓归档的运行。用本仓重新启动八件实验得到 86.74 仿真秒、8/8 正确入桶，与归档记录相差一个 20 ms 控制周期。

在仓库根目录执行 `make verify` 可核对六组视觉报告，并从初始状态和伺服指令**重新积分**两组并行试验。它只需要 uv、Git 和 Make。上表均为仿真时间，推理另外记录电脑墙钟时间。[验证口径与原始记录](docs/validation.md)

## 软件与引擎的分工

MuJoCo 提供相机、接触和状态反馈。MobileSAM 从 RGB 分割目标，几何抓姿模块从配准深度计算平行爪的位姿和开口。独立纸盒示例用本仓的路点规划与 IK，完整八件场景使用外部规划器及其 ROS 接口。现场参考方案的 RealSense、SAM 3.1 和 AnyGrasp 与本仓的 CPU 实现逐项列在架构说明里。[技术栈与实现原理](docs/architecture.md)

后续方向是让 Coding Agent 通过 Robot Plugin 调用观测、规划、执行和结果查询，并在 MuJoCo 与已标定的真机驱动之间选择后端。当前仓库交付的是仿真执行和复现实验。

[运行与故障排查](docs/runbook.md) · [模型、资产和依赖来源](THIRD_PARTY_NOTICES.md)
