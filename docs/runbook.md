# 运行与排查

所有命令均从仓库根目录执行。只看演示可直接打开[在线逐件视觉](../media/online-1x.mp4)或[移动托盘失败与恢复](../media/moving-tray-1x.mp4)。文件均为 1× 仿真时间。

## 独立的纸盒抓取

在 Apple Silicon Mac 上执行 `make demo`。从公开来源取得经过 SHA-256 校验的 MobileSAM 权重后，uv 会建立 Python 3.12 环境。预期得到 L1 纸盒、双指夹持与稳定落桶，在本次 `runs/demo-…/` 里查看机位与全景的同屏录像。已有这份权重时可设置 `MOBILE_SAM_CHECKPOINT` 指向本地文件。

想改变初始摆位，可以在第一次运行后执行以下命令。种子只控制纸盒的放置位置和朝向，控制器从新拍摄的 RGB-D 计算抓姿。

```bash
uv run --locked --extra demo python workcell/standalone.py --seed 7
```

## 复核双臂物理结果

需要 Git、Make 和 uv。uv 按锁文件准备 Python 3.12、MuJoCo 3.3.7 和 NumPy 2.2.6。这条路径无需 ROS、模型权重或外部规划器源码。已在 Apple Silicon macOS 验证。

```bash
make verify
```

核对六组在线报告后，预期先输出 `67.62 simulation seconds, 8/8 settled in correct bins`，再输出同样格式的 `60.62`。每组分别报告意外接触和最大状态差。任一轨迹误差、接触或入桶检查失败即返回非零状态。[环境锁](../uv.lock) · [控制记录](../benchmarks/parallel)

## 从新画面重新抓取

需要 Apple Silicon Mac、macOS 命令行开发工具和分拣规划器提交 `de9d834f8fea3721b1e13d21a1b659740030168a` 的已授权源码。已有本地检出或该提交的源码包可直接使用。在线入口会验证源文件指纹，在独立目录构建 ROS 2 消息与两个仿真适配文件。[分拣规划器提交](https://github.com/ChenyuanLiu92/auto-garbage-sorting/commit/de9d834f8fea3721b1e13d21a1b659740030168a) · [指纹清单](../workcell/phase2-source.json)

```bash
export PHASE2_REPO="/absolute/path/to/auto-garbage-sorting"
make online
```

将示例路径替换为本机源码目录。首次运行会准备锁定版本的 ROS 2、PyTorch CPU 环境和校验过的 MobileSAM 权重，需联网。已有本地权重时，可在命令前设置 `MOBILE_SAM_CHECKPOINT` 指向该文件。以后在同一工作目录中重跑会复用环境和权重。[Pixi 环境](../workcell/cpu_env/pixi.toml) · [权重清单](../workcell/cpu_vendor/MobileSAM/MANIFEST.json)

| 目的 | 根目录命令 |
| --- | --- |
| 八件混放，重新拍照并走短路径 | `make online` |
| 相同摆位，重跑原示教持物路径 | `bash workcell/Run_CPU_Sorting.command --scene mixed_eight --carry-route taught` |
| 移动托盘，观察首抓与复抓 | `make tray` |
| 三件并排，检验误碰 | `bash workcell/Run_CPU_Sorting.command --scene jaw_clearance --carry-route shortcut` |
| 复现随机摆位并跳过录像编码 | `bash workcell/Run_CPU_Sorting.command --scene random --seed 20261210 --carry-route shortcut --no-video` |

直接调用脚本时 `--carry-route` 默认为 `taught`，无参数的启动器与 `make online` 都会选择 `mixed_eight` 加 `shortcut`。以上对照保持 `ultra_fast` 运动配置。另需与早期速度配置比较时，可同时指定 `--speed-profile default --carry-route taught`。

## 到哪里看结果

默认每次在 `workcell/cpu_runs/` 下新建时间戳目录。用 `--out "$PWD/runs/my-trial"` 可指定尚不存在的目录。需要对照两次运行时分别指定不同路径。

| 输出 | 如何阅读 |
| --- | --- |
| `replay.mp4` | 15 fps 原速回放。播放时可同时看工位全景、当前 RGB/深度和最近一次识别及其时间 |
| `results.json` | `trials[].observations` 给出采图、推理、候选和规划时间。`actions` 含观察 ID、目标桶、实际落点、接触及失败原因 |
| `observations/` | 同一个观测 ID 的 PNG 和 JSON 保存当时看到的物料、遮挡、掩码和抓姿候选 |
| `replays/<scene>/replay.npz` | 每个控制周期的仿真状态，可重建录像 |

已有可对照的[完整八件运行与相机观测](../benchmarks/online/mixed-eight)。录像含起止展示帧，整轮耗时以 `first_to_final_capture_sim_s` 为准。

## 常见情况

- **进桶了，程序仍返回 1。** 看 `trials[].passed` 和每次动作的 `verified_success`。移动托盘基准会先夹空再成功。返回 1 与报告中的整轮失败一致，录像仍然保存。若没有生成完整报告，再检查终端中的安装或运行报错。
- **分割图不动。** 中栏是当前相机，右栏显示最近一次用于规划的分割。下一次复拍时，右栏时间戳会更新。
- **找不到源码或提交不符。** 检查 `PHASE2_REPO` 是否指向含 `src/`、`ros2/` 和 `configs/` 的固定版本。使用 ZIP 时应指向解压后的根目录。独立物理验证可用 `make verify`。
- **需要同时运行两个在线试验。** 为第二个进程设置独立的 `CPU_SORT_DOMAIN`。回看两条轨迹或播放 MP4 无需启动 ROS。
