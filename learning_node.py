#!/usr/bin/env python3
"""Best-effort RGB-D recorder; model training is performed separately."""
import json
import math
import hashlib
import fcntl
import os
import queue
import threading
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from std_msgs.msg import String
from sensor_msgs.msg import Image
from geometry_msgs.msg import PointStamped
from fast_arm_stem_learning.overlay import draw_overlay
from fast_arm_stem_learning.sample_store import SampleStore
from fast_arm_stem_learning.point3d import (PointCloudRegressor, make_points, fitted_xyz,
    transform_to_chassis, project_to_roi, occluded_rgb)
from fast_arm_stem_learning.spatial_data import SpatialJournal, unpack_spatial, weak_target
from fast_arm_stem_learning.npu_features import NPUPrototypeEncoder
from fast_arm_stem_learning.fallback_diagnostic import FallbackDiagnostic

class LearningNode(Node):
    def __init__(self, *, record_only=True):
        super().__init__('stem_learning')
        self.record_only = record_only
        self.work = queue.Queue(maxsize=64)
        self.stopping = threading.Event()
        self.dropped = 0
        self.state_pub = self.create_publisher(String, '/stem_learning/status', 10)
        if not self.record_only:
            self.config_lock = threading.Lock()
            self.cut_offsets = {}
            self.overlays = {(arm,backend): self.create_publisher(Image,
                f'/arm{arm}/stem_learning/overlay_{backend}', 1)
                for arm in (1,2) for backend in ('cpu','npu')}
            self.points = {(arm,backend): self.create_publisher(PointStamped,
                f'/arm{arm}/stem_learning/shadow_point_chassis_{backend}', 1)
                for arm in (1,2) for backend in ('cpu','npu')}
            self.cut_points = {(arm,backend): self.create_publisher(PointStamped,
                f'/arm{arm}/stem_learning/shadow_cut_tcp_chassis_{backend}', 1)
                for arm in (1,2) for backend in ('cpu','npu')}
        qos = QoSProfile(depth=32, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.subscriptions_keep = []
        for arm in (1,2):
            sample_topic = f'/camera{arm}/rgbd405_{arm}/picking/learning_sample'
            event_topic = f'/arm{arm}/picking/learning_event'
            self.subscriptions_keep.append(self.create_subscription(String, sample_topic,
                lambda msg, a=arm: self.enqueue('sample', a, msg.data), qos))
            self.subscriptions_keep.append(self.create_subscription(String, event_topic,
                lambda msg, a=arm: self.enqueue('event', a, msg.data), qos))
            if not self.record_only:
                status_qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
                self.subscriptions_keep.append(self.create_subscription(String, f'/arm{arm}/picking/status',
                    lambda msg, a=arm: self.arm_status(a,msg.data), status_qos))
        self.worker = threading.Thread(target=self.run_worker, daemon=True, name='stem-learning-io')
        self.worker.start()
        self.get_logger().info('Stem sample recorder running; online training disabled' if self.record_only else
            'Legacy shadow learner running: weak geometry labels; no motion authority')

    def arm_status(self, arm, data):
        try:
            value=json.loads(data)
            height=value.get('cut_height_above_stem_m')
            if (value.get('arm_id')!=arm or value.get('world_frame')!='chassis_link'
                    or type(height) not in (int,float) or not math.isfinite(height) or not 0<height<=.05):
                raise ValueError('invalid active cut configuration')
            with self.config_lock:
                self.cut_offsets[arm]=float(height)
        except (TypeError,ValueError,json.JSONDecodeError):
            with self.config_lock:
                self.cut_offsets.pop(arm,None)

    def enqueue(self, kind, arm, data):
        try:
            if len(data) > (2_100_000 if kind == 'sample' else 4096):
                raise ValueError('message too large')
            self.work.put_nowait((kind, arm, data))
        except (queue.Full, ValueError):
            self.dropped += 1
            if self.dropped == 1 or self.dropped % 100 == 0:
                self.get_logger().warning(f'Learning messages dropped: {self.dropped}')

    def run_worker(self):
        root = Path(os.environ.get('FAST_ARM_LEARNING_DATA', '~/fast_arm_data/stem_learning')).expanduser()
        store = encoder = None
        try:
            store = SampleStore(root)
            if self.record_only:
                self.record_samples(store)
                return
            cpu_journal, npu_journal = SpatialJournal(store.db, 'xyz_cpu'), SpatialJournal(store.db, 'xyz_npu')
            try:
                cpu_model = PointCloudRegressor(root / 'checkpoints' / 'point3d_cpu_v1.json', min_samples=5)
            except Exception as exc:
                cpu_model = None
                self.get_logger().error(f'CPU model disabled; samples still recorded: {type(exc).__name__}: {exc}')
            npu_model = None
            if os.environ.get('FAST_ARM_LEARNING_ENABLE_NPU', '0') == '1':
                try:
                    default_npu = Path(__file__).resolve().parent / 'models/best_with_ai_label_416.rknn'
                    npu_path = Path(os.environ.get('FAST_ARM_NPU_MODEL', default_npu)).expanduser()
                    encoder = NPUPrototypeEncoder(npu_path)
                    npu_model = PointCloudRegressor(root / 'checkpoints' / 'point3d_npu_v2.json', min_samples=5, use_npu=True)
                    self.get_logger().info('NPU segmentation prototype enabled for background shadow learning')
                except Exception as exc:
                    if encoder is not None:
                        encoder.close()
                    encoder = npu_model = None
                    self.get_logger().warning(f'NPU features unavailable, using CPU shadow model: {type(exc).__name__}: {exc}')
            while not self.stopping.is_set() or not self.work.empty():
                try:
                    kind, arm, raw = self.work.get(timeout=.1)
                except queue.Empty:
                    pending = cpu_journal.pending() if cpu_model is not None else None
                    if pending is not None:
                        model, journal, backend = cpu_model, cpu_journal, 'cpu_rgbd'
                    else:
                        pending = npu_journal.pending() if npu_model is not None else None
                        model, journal, backend = npu_model, npu_journal, 'npu_segmentation_prototype'
                    if pending is None:
                        continue
                    sample_id, arm, raw = pending
                    try:
                        item = json.loads(raw)
                        inputs = unpack_spatial(item)
                        status = dict(arm=arm, sample_id=item['sample_id'], prediction=None,
                                      model=model.status(arm), outcome='unknown', backend=backend,
                                      result_reason=item.get('reason'),
                                      observed_stem_owned=item.get('stem_association_verified') is True,
                                      algorithm='fruit_relative_pointcloud_xyz', stage=item.get('stage'),
                                      fit_label_valid=False, training_updated=False)
                        if inputs is not None:
                            rgb, depth, labels, fruit_id, group_id, scale, roi = inputs
                            npu_input = None
                            if backend == 'npu_segmentation_prototype':
                                try:
                                    npu_input = encoder.extract(rgb)
                                except Exception as exc:
                                    self.get_logger().warning(f'NPU extraction failed; CPU model continues: {type(exc).__name__}: {exc}')
                                    encoder.close()
                                    encoder = npu_model = None
                                    continue
                            points = make_points(item, inputs, npu_features=npu_input)
                            status['roi_xyxy'] = roi
                            if points is not None:
                                features, anchor = points
                                prediction = model.predict(arm, features, anchor)
                                if prediction is not None:
                                    prediction['point_chassis_m'] = transform_to_chassis(item, prediction['point_camera_m'])
                                    prediction['chassis_frame'] = 'chassis_link' if prediction['point_chassis_m'] is not None else None
                                    prediction['transform_stamp_ns'] = item['capture_stamp_ns'] if prediction['point_chassis_m'] is not None else None
                                    with self.config_lock:
                                        height = self.cut_offsets.get(arm)
                                    prediction['cut_height_above_stem_m'] = height
                                    prediction['cut_tcp_chassis_m'] = (None if height is None or prediction['point_chassis_m'] is None else
                                        [*prediction['point_chassis_m'][:2],prediction['point_chassis_m'][2]+height])
                                    self.publish_point(arm, backend, item, prediction)
                                status['prediction'] = prediction
                                target = weak_target(item, roi)
                                overlay_uv = project_to_roi(item, roi, prediction['point_camera_m']) if prediction else None
                                self.publish_overlay(arm, backend, item, rgb,
                                    {'pixel_uv': overlay_uv} if overlay_uv is not None else None, target)
                                fit = fitted_xyz(item,roi)
                                if fit is not None:
                                    status['fit_label_valid'] = True
                                    status['observed_stem_owned'] = True
                                    status['fit_label_source'] = ('stem_backup' if item.get('stage') in ('group','fruit') else 'stem_fit')
                                    stable_id = hashlib.sha256(sample_id.encode()).hexdigest()
                                    seed = int(stable_id[:16],16)
                                    occluded_npu = npu_input
                                    occluded = None
                                    if backend == 'npu_segmentation_prototype':
                                        try:
                                            occluded_npu = encoder.extract(occluded_rgb(inputs,seed))
                                        except Exception as exc:
                                            self.get_logger().warning(f'NPU occlusion training skipped: {type(exc).__name__}: {exc}')
                                            occluded_npu = None
                                    if backend != 'npu_segmentation_prototype' or occluded_npu is not None:
                                        occluded = make_points(item, inputs, npu_features=occluded_npu, occlusion_seed=seed)
                                    status['training_updated'] = model.update(arm=arm, sample_id=stable_id,
                                        features=features, anchor=anchor, fit_camera_m=fit, source='geometry_weak',
                                        same_frame=True, association_valid=True, depth_valid=True,
                                        occluded_features=occluded[0] if occluded is not None else None)
                            else:
                                status['input_reason'] = 'fruit_anchor_or_visible_pointcloud_missing'
                        status['model_after_update'] = model.status(arm)
                        journal.complete(sample_id, arm, status)
                        self.state_pub.publish(String(data=json.dumps(status, separators=(',',':'))))
                    except Exception as exc:
                        self.get_logger().warning(f'Spatial update deferred: {type(exc).__name__}: {exc}')
                        self.stopping.wait(1.0)
                    continue
                try:
                    item = json.loads(raw)
                    if kind == 'event':
                        store.add_event(arm, item)
                    else:
                        if not store.add_sample(arm, item):
                            self.get_logger().warning('Learning sample duplicate or storage cap reached')
                except Exception as exc:
                    self.get_logger().warning(f'Learning message skipped: {type(exc).__name__}: {exc}')
                finally:
                    self.work.task_done()
        except Exception as exc:
            self.get_logger().error(f'Learning worker stopped: {type(exc).__name__}: {exc}')
        finally:
            if encoder is not None:
                encoder.close()
            if store is not None:
                store.close()

    def record_samples(self, store):
        """Record observations and predict from associated view or failed stem frames."""
        predictor = None
        checkpoint = Path(os.environ.get('FAST_ARM_SHADOW_MODEL',
            str(Path(__file__).resolve().parent / 'models' / 'stem_shared_candidate_20261117.json'))).expanduser()
        try:
            predictor = FallbackDiagnostic(checkpoint)
            self.get_logger().info(
                f'Stem fallback model loaded: {checkpoint}; sha256={predictor.checkpoint_sha256}')
            if predictor.group_sha256:
                self.get_logger().info(f'Group RGB-D predictor loaded; sha256={predictor.group_sha256}')
            if predictor.group_error:
                self.get_logger().warning(f'Group RGB-D model unavailable: {predictor.group_error}')
        except Exception as exc:
            self.get_logger().warning(f'Shadow model unavailable; recording continues: {type(exc).__name__}: {exc}')
        while not self.stopping.is_set() or not self.work.empty():
            try:
                kind, arm, raw = self.work.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                item = json.loads(raw)
                if kind == 'event':
                    store.add_event(arm, item)
                else:
                    saved = store.add_sample(arm, item)
                    if not saved:
                        self.get_logger().warning('Learning sample duplicate or storage cap reached')
                    prediction = None
                    diagnostics = {}
                    if predictor is not None:
                        try:
                            prediction = predictor.estimate(arm, item, diagnostics=diagnostics)
                        except Exception as exc:
                            self.get_logger().warning(f'Shadow prediction skipped: {type(exc).__name__}: {exc}')
                    self.state_pub.publish(String(data=json.dumps(dict(
                        arm=arm, sample_id=item['sample_id'], stage=item['stage'],
                        mode='record_only', saved=saved, training_updated=False,
                        prediction=prediction, dropped=self.dropped, **diagnostics), separators=(',', ':'))))
            except Exception as exc:
                self.get_logger().warning(f'Learning message skipped: {type(exc).__name__}: {exc}')
            finally:
                self.work.task_done()

    def publish_point(self, arm, backend, item, prediction):
        mode = 'npu' if backend == 'npu_segmentation_prototype' else 'cpu'
        for publisher,point in ((self.points[(arm,mode)],prediction.get('point_chassis_m')),
                                (self.cut_points[(arm,mode)],prediction.get('cut_tcp_chassis_m'))):
            if point is None or publisher.get_subscription_count() == 0:
                continue
            try:
                message = PointStamped()
                message.header.frame_id = 'chassis_link'
                stamp = item['capture_stamp_ns']
                message.header.stamp.sec, message.header.stamp.nanosec = divmod(int(stamp),1_000_000_000)
                message.point.x, message.point.y, message.point.z = map(float,point)
                publisher.publish(message)
            except Exception as exc:
                self.get_logger().warning(f'3D shadow point skipped: {type(exc).__name__}: {exc}')

    def publish_overlay(self, arm, backend, item, rgb, prediction, reference):
        publisher = self.overlays[(arm, 'npu' if backend == 'npu_segmentation_prototype' else 'cpu')]
        if publisher.get_subscription_count() == 0:
            return
        try:
            point = prediction.get('pixel_uv') if isinstance(prediction,dict) else None
            image = draw_overlay(rgb, point, reference)
            message = Image()
            message.header.frame_id = item['camera_frame']
            stamp = item['capture_stamp_ns']
            message.header.stamp.sec = int(stamp//1_000_000_000)
            message.header.stamp.nanosec = int(stamp%1_000_000_000)
            message.height, message.width = image.shape[:2]
            message.encoding = 'rgb8'
            message.is_bigendian = 0
            message.step = message.width*3
            message.data = image.tobytes()
            publisher.publish(message)
        except Exception as exc:
            self.get_logger().warning(f'Shadow overlay skipped: {type(exc).__name__}: {exc}')

    def destroy_node(self):
        self.stopping.set()
        self.worker.join(timeout=2.0)
        return super().destroy_node()

def main():
    root = Path(os.environ.get('FAST_ARM_LEARNING_DATA', '~/fast_arm_data/stem_learning')).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.learner.lock').open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('Stem learner already running', flush=True)
        return
    try:
        os.nice(5)
    except OSError:
        pass
    rclpy.init()
    node = LearningNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
