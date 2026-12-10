# Third-party sources

| Component | Source and files |
| --- | --- |
| DUCO GCR5-910 | URDF, SRDF and seven STL meshes from [duco_ros2_driver at `72366b9`](https://github.com/yizhongzhang1989/duco_ros2_driver/tree/72366b9b2b46b61c2f9e362572b1d6b2a5d939d6/src/duco_support). The upstream [root license](workcell/assets/LICENSE-duco_ros2_driver.txt) is MIT. The [package manifest](workcell/assets/duco_support-package.xml) lists BSD. |
| MobileSAM | Inference code from [MobileSAM at `f706ad9`](https://github.com/ChaoningZhang/MobileSAM/tree/f706ad9c4eb7f219c00d9050e46328518ffb65d2), under [Apache 2.0](workcell/cpu_vendor/MobileSAM/LICENSE). The checkpoint downloads separately and is verified against the [SHA-256 manifest](workcell/cpu_vendor/MobileSAM/MANIFEST.json). |
| ROS 2 planner | The full workcell uses an authorized copy of [auto-garbage-sorting at `de9d834`](https://github.com/ChenyuanLiu92/auto-garbage-sorting/commit/de9d834f8fea3721b1e13d21a1b659740030168a). This repository includes the [simulation patch](workcell/cpu_backend.patch) and [source fingerprints](workcell/phase2-source.json). |

Python dependencies are pinned in [uv.lock](uv.lock). The Apple silicon ROS 2 environment is pinned in [pixi.lock](workcell/cpu_env/pixi.lock). The [reference samples](workcell/cpu_assets/reference_features.json) and videos were generated in simulation.
