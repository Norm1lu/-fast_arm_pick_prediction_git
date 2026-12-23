# 构建、采集与离线训练

五条示例用于验证推理。训练要另备带拟合标签的采集数据和累计训练库。两份模型已经随文件夹提供，直接运行示例时可跳过这一页。

## 可选的 ROS 2 构建

在安装了 ROS 2 Jazzy、colcon 和 ament 的 Ubuntu 环境执行以下命令。

```bash
bash tools/build.sh
source /opt/ros/jazzy/setup.bash
source install/local_setup.bash
```

构建只生成 `fast_arm_stem_learning` 包。它不会启动节点。如果需要在**独立的测试环境**中接收模拟样本，另开测试终端并使用相同的测试域和话题。以下命令会启动记录节点并在本文件夹写入样本。

```bash
export ROS_DOMAIN_ID=211 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export FAST_ARM_LEARNING_DATA="$PWD/data/recordings"
export FAST_ARM_SHADOW_MODEL="$PWD/models/stem_shared_candidate_20261117.json"
ros2 run fast_arm_stem_learning learning_node.py
```

## 使用已有数据库训练

训练脚本会同步新样本、追加训练记录并写入累计库。使用停录后的完整数据库副本，或用 SQLite 在线备份生成一致的快照。不要把工作库软链接到原机。默认不附带完整数据。

| 独立目录下的路径 | 所需内容 |
| --- | --- |
| `data/recordings/samples.sqlite3` | 采集库副本。原机默认位置为 `~/fast_arm_data/stem_learning/samples.sqlite3` |
| `data/stem_learning/training.sqlite3` | 主工程中同相对路径的累计库副本，包含实拍样本、冻结的数据划分及 simulated_stems 表 |
| `results/validation/stem_learning_retrain_20261118/report.json` | 随附的历史初始划分记录 |

```bash
python3 -m venv .venv-train
source .venv-train/bin/activate
python3 -m pip install -r requirements/train.txt
bash tools/train.sh runs/experiment-01
```

[训练入口](../tools/train.sh)只读取上表指定位置的训练输入，调用 [train_scene_batch.py](../tools/train_scene_batch.py) 并固定传入 `--no-deploy`，输出目录须为新目录。它会保留基线、训练两组场景修正模型并生成邻果复核报告。候选模型位于输出目录的 `fruit/` 和 `group/` 下。直接调用原始训练程序时应注意其默认部署选项。

自行构建训练库时参考 [consolidate_training.py](../tools/consolidate_training.py) 和[历史技术记录](MODEL.md)。已有累计库可直接读取仿真样本。重新生成仿真数据需要原 MuJoCo 场景与存档，并通过 `FAST_ARM_MUJOCO_DIR` 指定外部仿真工程目录。历史 NPU 试验需另备对应的 RKNN 运行时，使用 `FAST_ARM_NPU_MODEL` 指定权重路径。单独调用原生圆柱拟合需要识别工程的 ROS 包及原生库。
