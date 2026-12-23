"""Optional frozen segmentation prototype features; never a keypoint prediction.

Use in an isolated .venv-perception worker. Failure raises FeatureUnavailable;
the caller must skip these features, not invent zeros or trust them for motion.
"""
from pathlib import Path
import numpy as np

CHANNELS = (0, 8, 16, 24)
INPUT_SIZE = 416
PROTO_SIZE = 104
MAX_SIDE = 320


class FeatureUnavailable(RuntimeError):
    """NPU, runtime, model, input, or output cannot provide valid features."""


def _cv2():
    try:
        import cv2
        return cv2
    except Exception as exc:
        raise FeatureUnavailable('OpenCV runtime unavailable') from exc


def letterbox_rotated(rgb):
    """Match the deployed segmentation's 180 degree rotation and letterbox."""
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 2 or max(rgb.shape[:2]) > MAX_SIDE):
        raise FeatureUnavailable('invalid RGB ROI; expected uint8 HxWx3 and sides 2..320')
    cv2 = _cv2()
    h, w = rgb.shape[:2]
    scale = min(INPUT_SIZE / w, INPUT_SIZE / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    left, top = (INPUT_SIZE - nw) // 2, (INPUT_SIZE - nh) // 2
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
    rotated = cv2.flip(rgb, -1)
    canvas[top:top+nh, left:left+nw] = cv2.resize(rotated, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas


def prototype_to_roi(prototype, height, width):
    """Match inference_worker.rknn_masks prototype unpadding, then undo 180°."""
    if (not isinstance(prototype, np.ndarray) or prototype.shape != (1, 32, PROTO_SIZE, PROTO_SIZE)
            or prototype.dtype.kind != 'f' or not np.isfinite(prototype).all()
            or type(height) is not int or type(width) is not int
            or min(height, width) < 2 or max(height, width) > MAX_SIDE):
        raise FeatureUnavailable('invalid segmentation prototype or ROI dimensions')
    cv2 = _cv2()
    gain = min(PROTO_SIZE / height, PROTO_SIZE / width)
    px, py = (PROTO_SIZE - width * gain) / 2, (PROTO_SIZE - height * gain) / 2
    left, top = round(px - 0.1), round(py - 0.1)
    right, bottom = PROTO_SIZE - round(px + 0.1), PROTO_SIZE - round(py + 0.1)
    if not (0 <= left < right <= PROTO_SIZE and 0 <= top < bottom <= PROTO_SIZE):
        raise FeatureUnavailable('prototype padding produced an empty crop')
    channels = prototype[0, list(CHANNELS), top:bottom, left:right]
    bounded = np.tanh(channels.astype(np.float32, copy=False) / np.float32(4.0))
    hwc = np.ascontiguousarray(np.transpose(bounded, (1, 2, 0)))
    mapped = cv2.resize(hwc, (width, height), interpolation=cv2.INTER_LINEAR)
    mapped = np.ascontiguousarray(cv2.flip(mapped, -1), dtype=np.float32)
    if mapped.shape != (height, width, 4) or not np.isfinite(mapped).all():
        raise FeatureUnavailable('invalid mapped NPU features')
    return mapped


class NPUPrototypeEncoder:
    """A resident RKNN segmentation runtime used solely for shadow features."""
    def __init__(self, model_path, *, core_mask=None, runtime_factory=None):
        path = Path(model_path)
        if not path.is_file():
            raise FeatureUnavailable('segmentation RKNN model not found')
        if runtime_factory is None:
            try:
                from rknnlite.api import RKNNLite
                runtime_factory = RKNNLite
                if core_mask is None:
                    core_mask = RKNNLite.NPU_CORE_0
            except Exception as exc:
                raise FeatureUnavailable('RKNNLite unavailable') from exc
        self.runtime = None
        try:
            runtime = runtime_factory()
            self.runtime = runtime
            if runtime.load_rknn(str(path)) != 0:
                raise FeatureUnavailable('RKNN model load failed')
            options = {} if core_mask is None else {'core_mask': core_mask}
            if runtime.init_runtime(**options) != 0:
                raise FeatureUnavailable('NPU runtime initialization failed')
        except Exception as exc:
            self.close()
            if isinstance(exc, FeatureUnavailable):
                raise
            raise FeatureUnavailable('NPU runtime initialization failed') from exc

    def extract(self, rgb):
        canvas = letterbox_rotated(rgb)
        if self.runtime is None:
            raise FeatureUnavailable('NPU runtime closed')
        try:
            outputs = self.runtime.inference(inputs=[canvas[None]], data_format='nhwc')
        except Exception as exc:
            raise FeatureUnavailable('NPU inference failed') from exc
        if not isinstance(outputs, (list, tuple)) or len(outputs) < 2:
            raise FeatureUnavailable('missing segmentation prototype')
        return prototype_to_roi(outputs[1], int(rgb.shape[0]), int(rgb.shape[1]))

    def close(self):
        runtime, self.runtime = self.runtime, None
        if runtime is not None:
            try:
                runtime.release()
            except Exception:
                pass
