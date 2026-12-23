# 独立目录验证记录

2026-12-23 在本机完成。将预测包和模型移到 Git 仓库根目录后，重新构建并执行了全部包内测试和离线检查。离线测试用 Python 3.12、NumPy 1.26.4 和 OpenCV 4.6.0，清除原工程的 Python 路径后执行。ROS 构建仅加载 Jazzy 基础环境，输出放在交付目录以外。

| 验证 | 结果 |
| --- | --- |
| `python3 tools/check.py` | 6 项通过，覆盖模型和来源文件、同帧归属、错误臂号、未验证目标、实拍回放及预览 |
| `bash tools/build.sh` | 1 个 ROS 2 包构建成功 |
| `bash tools/test_ros.sh` | 独立网络、进程间通信和共享内存环境内 108 项通过。需要 PyTorch 的 1 项另测 |
| 训练环境单测 | `test_legacy_scene_baseline.py` 单独通过。包内合计 109 项 |
| 预览 | 本地 Chromium 确认 5 张画面、4 个投影标记、1 条遮挡拒绝。无需服务器 |

## 三维输出复核

| 相机 | 输入 | X / Y / Z 毫米 | 原图 u / v 像素 |
| --- | --- | --- | --- |
| 1 | 单果 | −9.03 / 33.99 / 186.09 | 302.75 / 302.41 |
| 1 | 果组 | −10.16 / 31.43 / 186.94 | 300.47 / 296.69 |
| 2 | 单果 | −100.49 / −29.54 / 216.64 | 132.51 / 185.15 |
| 2 | 果组 | −100.71 / −28.89 / 218.35 | 133.50 / 186.71 |
| 2 | 前景遮挡 | 无预测点 | foreground_at_fruit |

[参考值](../examples/expected.json)来自当前权重在原始样本上的离线推理。示例特意选取了同帧双分支均有输出的记录和一条拒绝记录，只检验回放一致性。本次没有测量实机采摘精度和成功率。未重新训练整套模型、部署服务或操作机械臂。

## 复现

```bash
sha256sum --check --quiet SHA256SUMS
python3 -B tools/check.py
bash tools/build.sh
export TRAIN_PYTHON="$PWD/.venv-train/bin/python"
bash tools/test_ros.sh
PYTHONPATH="$PWD" "$TRAIN_PYTHON" -B -m unittest discover -s tests -p test_legacy_scene_baseline.py
```

构建和模拟测试需要 ROS 2 Jazzy 及支持用户和网络命名空间的 Linux。训练相关测试还需要已安装 PyTorch 的训练环境。模拟测试工具在无法创建隔离环境时会中止。默认运行离线回放无需上述环境。
