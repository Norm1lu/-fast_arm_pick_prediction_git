# 草莓采摘点位置预测

用已完成实例分割的同帧 RGB、深度和掩码，估计果柄上的三维候选采摘点。单果模型使用已确认归属的果实作为锚点。只有果组和深度时，果组模型可独立预测。两台相机共用这一对模型。

**直接打开 [实拍样本预览](examples/preview.html)**，可对照同一帧的单果和果组预测，查看图上的圆心、三维坐标和原图像素。最后一个例子展示前景遮挡时的拒绝结果。页面内嵌图像，可断网打开。

## 根目录结构

| 路径 | 内容 |
| --- | --- |
| [fast_arm_stem_learning/](fast_arm_stem_learning/) | 预测模型、点云处理和遮挡判断 |
| [models/](models/) | 单果和果组的两份模型权重 |
| [tools/](tools/) · [tests/](tests/) | 离线预测、构建、训练和回归测试 |
| [examples/](examples/) · [docs/](docs/) | 实拍样本、预览和接口文档 |
| [fast_arm_fruit_perception/](fast_arm_fruit_perception/) · [fast_arm_picking/](fast_arm_picking/) | 相机样本编码与果柄身份核验 |
| [learning_node.py](learning_node.py) | 可选的 ROS 2 记录节点 |

## 在本机运行

在这个文件夹里执行以下命令。离线预测只需 Python 3.10 及以上、NumPy 和 OpenCV，无需 ROS、显卡、相机或机械臂。

```bash
python3 tools/predict.py
python3 tools/check.py
```

新电脑如果没有 NumPy 或 OpenCV，可以先准备虚拟环境。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## 换成自己的样本

```bash
python3 tools/predict.py examples/arm2_fruit.json --json
python3 tools/predict.py examples/arm2_fruit.json examples/arm2_group.json --html replay.html
```

每个文件存一条 JSON。示例包含 `arm` 和 `sample`。如果保存的是相机 `learning_sample` 消息的原始 JSON 内容，使用 `python3 tools/predict.py --arm 2 camera.json` 指定来源。HTML 输出文件须使用新文件名。

普通输出显示毫米，JSON 的 `prediction.point_camera_m` 使用米。坐标属于采集该帧的相机，X 向右、Y 向下、Z 向前。图像坐标属于裁剪前的完整画面。两台相机各有原点，跨相机比较前需要完成坐标转换。

| 输入 | 这里的输出 |
| --- | --- |
| 已确认目标果和果组，深度有效 | 单果分支估计的果柄采摘点 |
| 只有有效果组和深度，使用 `group_rgbd` | 果组分支估计的候选点 |
| 归属失效、点云不足或前景遮挡等 | 可能返回空结果，保留可用的诊断原因 |
| 只有普通彩色图片 | 还需要深度、相机内参和实例分割结果 |

**使用边界**　预测保留 `calibrated=false` 和 `authorized_for_motion=false`。模型间的距离只能说明两种估计的差异。实机切割还需要核验果柄归属、采集时刻的手眼变换、工作空间和碰撞条件。

## 文件入口

| 要做的事 | 从这里开始 |
| --- | --- |
| 查看例子与预期数值 | [实拍预览](examples/preview.html) · [参考输出](examples/expected.json) |
| 从 Python 调用或接入相机数据 | [输入输出和 ROS 2 话题](docs/INTERFACES.md) · [离线入口](tools/predict.py) |
| 查看遮挡判断与点云计算 | [预测入口](fast_arm_stem_learning/fallback_diagnostic.py) · [单果](fast_arm_stem_learning/point3d.py) · [果组](fast_arm_stem_learning/group_point3d.py) |
| 查看当前模型 | [两份权重](models/) · [部署时的模型哈希](results/validation/stem_scene_20261218/deployment.json) |
| 重跑训练和验证 | [训练与构建](docs/TRAINING.md) · [本次验证](docs/VALIDATION.md) |
| 了解模型结构与历史实验 | [原工程技术记录](docs/MODEL.md) · [历史验证报告](results/validation/stem_scene_20261218/) |
| 核对来源与改动 | [整理范围](docs/EXTRACTION.md) · [来源清单](docs/SOURCE_MANIFEST.json) |
