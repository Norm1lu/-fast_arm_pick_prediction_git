#!/usr/bin/env python3
"""Run the frozen pick-point models on saved RGB-D samples, without ROS."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
FRUIT_MODEL = ROOT / 'models/stem_shared_candidate_20261117.json'
EXAMPLES = ROOT / 'examples'
DEMO = ('arm1_fruit', 'arm1_group', 'arm2_fruit', 'arm2_group', 'arm2_rejected')
sys.path.insert(0, str(ROOT))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

from fast_arm_stem_learning.fallback_diagnostic import FallbackDiagnostic
from fast_arm_stem_learning.sample_store import validate_sample


def load_models():
    predictor = FallbackDiagnostic(FRUIT_MODEL)
    if predictor.group_model is None:
        raise ValueError(predictor.group_error or '缺少果组模型 group_point3d.json')
    return predictor


def read_sample(path, requested_arm=None):
    obj = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(obj, dict):
        raise ValueError('输入应为一条 JSON 样本')
    arm = obj.get('arm', requested_arm)
    if type(arm) is not int or arm not in (1, 2):
        raise ValueError('请提供 arm 字段，或为相机原始消息指定 --arm 1 或 --arm 2')
    if requested_arm is not None and arm != requested_arm:
        raise ValueError('样本与命令行的臂号不一致')
    sample = obj.get('sample', obj)
    validate_sample(sample)
    frame = re.fullmatch(r'rgbd405_([12])_color_optical_frame', sample['camera_frame'])
    if frame and int(frame[1]) != arm:
        raise ValueError('相机光学坐标系与臂号不一致')
    return arm, sample


def infer(predictor, arm, sample):
    diagnostics = {}
    point = predictor.estimate(arm, sample, diagnostics=diagnostics)
    if point is None:
        status = 'rejected'
    elif not point['projection_in_group'] or point['projection_ambiguous']:
        status = 'review_only'
    else:
        status = 'estimate'
    return dict(arm=arm, sample_id=sample['sample_id'], camera_frame=sample['camera_frame'],
                branch='group' if sample.get('input_mode') == 'group_rgbd' else 'fruit',
                status=status, prediction=point, diagnostics=diagnostics)


def describe(row):
    branch = '果组' if row['branch'] == 'group' else '单果'
    prefix = f"相机 {row['arm']}  {branch}  {row['sample_id']}"
    p = row['prediction']
    if p is None:
        reason = row['diagnostics'].get('scene_rejection', '无有效候选，请核对样本归属、深度和投影')
        return f'{prefix}\n  拒绝预测  {reason}'
    xyz = ', '.join(f'{v*1000:.2f}' for v in p['point_camera_m'])
    uv = ', '.join(f'{v:.2f}' for v in p['projection_pixel'])
    note = '投影需复核' if row['status'] == 'review_only' else '预测点'
    return f'{prefix}\n  {note}  XYZ ({xyz}) mm    原图像素 ({uv})'


def main():
    parser = argparse.ArgumentParser(description='从相机 RGB-D 样本预测候选采摘点。省略文件时回放五个示例。')
    parser.add_argument('files', type=Path, nargs='*', help='每个文件包含一条 JSON 样本')
    parser.add_argument('--arm', type=int, choices=(1, 2), help='相机原始消息的臂号')
    parser.add_argument('--json', action='store_true', help='输出含米制坐标、模型哈希和诊断的 JSON 数组')
    parser.add_argument('--html', type=Path, help='新建本地预览 HTML，内含样本图像，不覆盖已有文件')
    args = parser.parse_args()
    if args.arm and not args.files:
        parser.error('--arm 仅用于指定文件')
    paths = args.files or [EXAMPLES / (name + '.json') for name in DEMO]
    try:
        predictor = load_models()
        rows = []
        samples = []
        for path in paths:
            arm, sample = read_sample(path, args.arm)
            rows.append(infer(predictor, arm, sample))
            samples.append(sample)
        output = (json.dumps(rows, ensure_ascii=False, allow_nan=False, indent=2)
                  if args.json else '\n'.join(map(describe, rows)) + '\n仅供离线核对，坐标系为各自相机光学坐标系。')
        if args.html:
            from preview import write_preview
            write_preview(args.html, rows, samples)
        print(output)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
