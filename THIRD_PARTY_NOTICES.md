# 依赖、来源与版本

| 组件 | 固定版本或来源 | 仓内内容 |
| --- | --- | --- |
| DUCO GCR5-910 机械臂 | [duco_ros2_driver 提交 72366b9](https://github.com/yizhongzhang1989/duco_ros2_driver/tree/72366b9b2b46b61c2f9e362572b1d6b2a5d939d6/src/duco_support) | URDF、SRDF 与七个 STL 文件。上游根目录标注 MIT，组件清单标注 BSD。保留[原仓许可证](workcell/assets/LICENSE-duco_ros2_driver.txt)与[原组件清单](workcell/assets/duco_support-package.xml) |
| MobileSAM | [MobileSAM 提交 f706ad9](https://github.com/ChaoningZhang/MobileSAM/tree/f706ad9c4eb7f219c00d9050e46328518ffb65d2) | 推理源码、[Apache 2.0 许可证](workcell/cpu_vendor/MobileSAM/LICENSE)和[文件指纹](workcell/cpu_vendor/MobileSAM/MANIFEST.json)。权重由运行入口按来源与 SHA-256 校验 |
| 外部分拣规划器 | [auto-garbage-sorting 提交 de9d834](https://github.com/ChenyuanLiu92/auto-garbage-sorting/commit/de9d834f8fea3721b1e13d21a1b659740030168a) | [源码指纹](workcell/phase2-source.json)和[仿真适配补丁](workcell/cpu_backend.patch)。运行时从使用者已获授权的源码目录构建 |
| 物理计算与在线环境 | MuJoCo 3.3.7、NumPy 2.2.6、PyTorch 2.8.0 CPU、ROS 2 Humble | [独立示例与物理验证锁文件](uv.lock) · [Apple Silicon 在线环境锁文件](workcell/cpu_env/pixi.lock) |

MuJoCo 工位、等效指爪、八类刚体物料、参考特征和本仓的分拣视频来自仿真实验。参考集的构建种子、采样数和摆位见[数据清单](workcell/cpu_assets/reference_features.json)。各上游许可适用于对应组件。
