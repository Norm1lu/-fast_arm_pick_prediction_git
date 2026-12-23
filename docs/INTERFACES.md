# 采摘点预测接口

## 离线调用

从独立目录执行。模型可在启动时只加载一次，后续逐条调用。这里使用相机 2 的示例。

```bash
python3 - <<'PY'
import json
from pathlib import Path
from fast_arm_stem_learning.fallback_diagnostic import FallbackDiagnostic

models = Path("models")
predictor = FallbackDiagnostic(models / "stem_shared_candidate_20261117.json")
record = json.loads(Path("examples/arm2_fruit.json").read_text())
diagnostics = {}
point = predictor.estimate(record["arm"], record["sample"], diagnostics=diagnostics)
print(point, diagnostics)
PY
```

[相机编码器](../fast_arm_fruit_perception/learning_sample.py)生成样本。[解码器](../fast_arm_stem_learning/spatial_data.py)检查数组、尺寸与归属。可直接查看[单果样本](../examples/arm2_fruit.json)和[同帧果组样本](../examples/arm2_group.json)。外层的 `arm` 由相机话题或记录库提供。

| 字段 | 约定 |
| --- | --- |
| `sample_id`、`request_id`、`capture_stamp_ns`、`camera_frame` | 一次请求中的采集证据。实例编号只能在对应请求和画面内使用 |
| `camera_k`、`camera_d`、`distortion_model`、`depth_scale_m` | 原图内参、畸变和每单位深度对应的米数 |
| `roi_xyxy` | 原图上左闭右开的裁剪范围，右下边界不计入 |
| `payload_format`、`payload` | `npz-base64-v1`。Base64 解码后为包含 rgb、depth、labels 的 NPZ |
| `rgb`、`depth`、`labels` | 彩色数组 uint8 H×W×3，深度 H×W，实例数组 uint16 3×H×W。三层依次为果实、果组、果柄，65535 表示重叠 |
| `association_verified` | 需由相机侧确认。目标不明确时保留拒绝，禁止补写归属证据 |
| 单果分支 | 在 group 或 fruit 阶段核对候选所属果组、果实、时间和相机。stem 阶段可接收已经锁定目标果但果柄拟合失败的样本 |
| 果组分支 | `input_mode=group_rgbd`、`fruit_component=0`，需要组掩码、组参考点和有效深度 |

## 读取结果

离线命令的 `--json` 总是输出数组，每条都有 `status`、`prediction` 和 `diagnostics`。命令正常完成也可能出现拒绝结果。脚本调用方应逐条检查。

- `estimate` 表示模型给出候选，投影在对应果组内且未标记重叠。
- `review_only` 表示存在估计，但投影在组外或有重叠，只能用于复核。
- `rejected` 表示 `prediction=null`。例如 `diagnostics.scene_rejection=foreground_at_fruit` 表示检测到果实前方的遮挡。部分早期检查没有细分原因。

`point_camera_m` 是相机光学坐标系中的 XYZ，单位米。`projection_pixel` 是原图中的 u、v。叠加到局部图时需减去对应裁剪框左上角。[预览代码](../tools/preview.py)对重新裁剪和像素中心做了处理。单果输出的 `fruit_camera_m` 是果实锚点，果组的 `reference_camera_m` 是组参考点。二者与采摘点分开记录。

## ROS 2 对接

可选的 [learning_node.py](../learning_node.py) 默认以 `record_only` 运行，保存样本并调用冻结模型。下列话题使用 `std_msgs/msg/String` 中的 JSON，N 为 1 或 2。

| 方向 | 话题 | 内容 |
| --- | --- | --- |
| 订阅 | `/cameraN/rgbd405_N/picking/learning_sample` | 原始样本对象，不需要离线文件的外层包装 |
| 订阅 | `/armN/picking/learning_event` | 采摘事件 |
| 发布 | `/stem_learning/status` | 保存状态、预测和可用的诊断 |

如需单独运行记录节点，请在独立测试域中使用自己的记录目录。不要让两个记录节点在同一业务域发布相同的状态话题。原工程的默认记录路径为 `~/fast_arm_data/stem_learning`，可用 `FAST_ARM_LEARNING_DATA` 覆盖。直接运行离线入口不涉及 ROS，也不访问采集库。

[身份核验](../fast_arm_picking/stem_identity.py)供回放和代码查阅。离线预测没有执行完整的采摘控制流程。
