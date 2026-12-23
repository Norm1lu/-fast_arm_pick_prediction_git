"""Frame-local instance labels; overlapping instances remain explicitly ambiguous."""
import struct
import zlib
import cv2
import numpy as np
from .mask_components import mask_components
from .inference_transport import recv_exact, send_iov_all

MASK_FORMAT = 'class_instances_v2'
AMBIGUOUS = 65535


def overlap_at(labels, u, v):
    """Read the original detector plane before component extraction erases overlaps."""
    return (labels is not None and 0 <= v < labels.shape[0] and 0 <= u < labels.shape[1]
            and labels[v, u] == AMBIGUOUS)


class MaskNms:
    """Suppress near-identical same-class masks, visited highest score first.

    Box NMS misses duplicate thin stems when predicted box widths differ. Keep
    the higher-confidence mask exactly; do not union masks or resolve ordinary
    crossing/overlapping instances, which must still become AMBIGUOUS.
    """
    def __init__(self):
        self.accepted = {}

    def keep(self, class_id, pixels, box):
        area = int(np.count_nonzero(pixels))
        if not area:
            return False
        x1, y1, x2, y2 = map(int, box)
        entries = self.accepted.setdefault(int(class_id), [])
        for previous, bounds, previous_area in entries:
            if min(area, previous_area) < .80 * max(area, previous_area):
                continue
            a, b, c, d = bounds
            left, top, right, bottom = max(x1, a), max(y1, b), min(x2, c), min(y2, d)
            if left >= right or top >= bottom:
                continue
            intersection = np.count_nonzero(
                pixels[top-y1:bottom-y1, left-x1:right-x1] &
                previous[top-b:bottom-b, left-a:right-a])
            if intersection >= .80 * (area + previous_area - intersection):
                return False
        entries.append((pixels, (x1, y1, x2, y2), area))
        return True


def add_instance(labels, mask, instance_id):
    """Keep detector identity instead of joining touching objects into one region."""
    if not 0 < instance_id < AMBIGUOUS:
        raise ValueError('Invalid instance ID')
    # Most cropped detections have no preceding instance in their box.
    # Index only once in this case. Crossings must remain ambiguous.
    if not np.any(labels):
        labels[mask] = instance_id
    else:
        labels[mask] = np.where(labels[mask] == 0, instance_id, AMBIGUOUS)


def send_label_masks(connection, labels, target_ids, width, height):
    if (not isinstance(labels, np.ndarray)
            or labels.shape != (len(target_ids), height, width) or labels.dtype != np.uint16):
        raise ValueError('Invalid instance label planes')
    if not labels.any():
        send_iov_all(connection, (struct.pack('!iII', 0, width, height),))
        return
    # Run-length-like regions compress well; avoid sending N full image masks.
    payload = zlib.compress(labels.astype('<u2', copy=False).tobytes(), level=1)
    send_iov_all(connection, (struct.pack('!iII', len(target_ids), width, height),
        target_ids.astype('<i4', copy=False), struct.pack('!I', len(payload)), payload))


def receive_label_masks(connection, count, width, height):
    size = struct.unpack('!I', recv_exact(connection, 4))[0]
    expected = count * width * height * 2
    if not 0 < size <= expected + 65536:
        raise ValueError('Invalid compressed instance mask size')
    decoder = zlib.decompressobj()
    raw = decoder.decompress(recv_exact(connection, size), expected + 1)
    if len(raw) != expected or not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
        raise ValueError('Invalid instance mask payload')
    labels = np.frombuffer(raw, '<u2').reshape(count, height, width)
    if np.any((labels > 300) & (labels != AMBIGUOUS)):
        raise ValueError('Instance ID exceeds detector bound')
    return labels


def labelled_components(source):
    """Measure all detector instances in one pass over foreground pixels.

    The detector IDs are already labels. Repeatedly scanning the entire image
    for each ID makes crowded scenes disproportionately slow; indexed reductions
    preserve those IDs, exact areas and bounds without another segmentation.
    """
    from .instance_components_native import native_labelled_components
    native = native_labelled_components(source)
    if native is not None:
        return native
    labels = np.asarray(source, np.int32).copy()
    labels[labels == AMBIGUOUS] = 0
    n = int(labels.max(initial=0)) + 1
    stats = np.zeros((n, 5), np.int32)
    centroids = np.full((n, 2), np.nan)
    y, x = np.nonzero(labels)
    if not len(x):
        return n, labels, stats, centroids
    ids = labels[y, x]
    area = np.bincount(ids, minlength=n)
    present = np.flatnonzero(area)
    # nonzero visits pixels in row-major order. Stable sorting preserves each
    # instance's y order, so its first and last pixels give exact vertical bounds.
    order = np.argsort(ids, kind='stable')
    count = area[present]
    ends = np.cumsum(count, dtype=np.intp)
    starts = ends - count
    sorted_x = x[order]
    left = np.minimum.reduceat(sorted_x, starts)
    right = np.maximum.reduceat(sorted_x, starts)
    top, bottom = y[order[starts]], y[order[ends-1]]
    stats[present] = np.column_stack((left, top, right-left+1, bottom-top+1, count))
    centroids[present, 0] = np.bincount(ids, weights=x, minlength=n)[present] / area[present]
    centroids[present, 1] = np.bincount(ids, weights=y, minlength=n)[present] / area[present]
    return n, labels, stats, centroids


class FrameMasks:
    """Unions for display, original detector labels for ownership, one RGB frame."""
    def __init__(self, unions, labels=None):
        self.unions = tuple(unions)
        self.labels = labels
        self.components_cache = {}

    def __getitem__(self, index):
        return self.unions[index]

    def __iter__(self):
        return iter(self.unions)

    def components(self, index):
        if index not in self.components_cache:
            self.components_cache[index] = (labelled_components(self.labels[index])
                if self.labels is not None else mask_components(self.unions[index]))
        return self.components_cache[index]


def frame_masks(class_ids, labels, target_ids):
    by_class = dict(zip(class_ids.tolist(), labels))
    empty = np.zeros(labels.shape[1:], np.uint16)
    ordered = tuple(by_class.get(cid, empty) for cid in target_ids)
    return FrameMasks(tuple(x != 0 for x in ordered), ordered)


def as_frame_masks(masks):
    return masks if isinstance(masks, FrameMasks) else FrameMasks(masks)


def refined_stem_masks(original, refined):
    """Test a local stem against the original fruit and group on the same exposure.

    The localizer may enlarge a group using its own stem hypothesis. That
    enlargement cannot independently establish ownership or cut-band support.
    Leave the original frame and all cached components intact for 3-D fallback.
    """
    for frame in (original, refined):
        if not isinstance(frame, FrameMasks) or frame.labels is None or len(frame.labels) != 3:
            return None
        for plane in frame.labels:
            if (not isinstance(plane, np.ndarray) or plane.ndim != 2 or plane.dtype != np.uint16
                    or plane.shape != original[0].shape):
                return None
    fruit, group, raw_stem = original.labels
    stem = refined.labels[2]
    if not np.any((stem != 0) & (stem != AMBIGUOUS)) or np.array_equal(stem, raw_stem):
        return None
    # A new candidate must not erase a known crossing. Keep these pixels
    # ambiguous through component extraction and the final projection check.
    stem = np.where(raw_stem == AMBIGUOUS, np.uint16(AMBIGUOUS), stem)
    proposal = FrameMasks((original[0], original[1], stem != 0), (fruit, group, stem))
    # Same exposure and identical fruit/group planes. Reuse their measured
    # geometry, but never reuse stem components, owners or crossing decisions.
    for index in (0, 1):
        if index in original.components_cache:
            proposal.components_cache[index] = original.components_cache[index]
    for name in ('fruit_candidates', 'group_fruit_ids'):
        if hasattr(original, name):
            setattr(proposal, name, getattr(original, name))
    if hasattr(original, 'group_records'):
        proposal.group_records = {
            gid: dict(record, stem_labels=stem) for gid, record in original.group_records.items()
        }
    return proposal


def project(point, info):
    p = np.asarray(point, float)
    k = np.asarray(info.k, float).reshape(3, 3)
    d = np.asarray(info.d, float)
    if p.shape != (3,) or not np.isfinite(p).all() or p[2] <= 0:
        return None
    if d.size and np.any(d):
        if info.distortion_model == 'equidistant':
            uv, _ = cv2.fisheye.projectPoints(p.reshape(1, 1, 3), np.zeros(3), np.zeros(3), k, d)
        elif info.distortion_model in ('plumb_bob', 'rational_polynomial'):
            uv, _ = cv2.projectPoints(p.reshape(1, 3), np.zeros(3), np.zeros(3), k, d)
        else:
            raise ValueError('Unsupported camera distortion model')
        return uv.reshape(2)
    return (k @ p)[:2] / p[2]


def central_region_bounds(shape, ratio):
    """Inclusive image bounds used by both cut validation and its overlay."""
    if not 0 < ratio <= 1:
        return None
    height, width = shape
    return ((1-ratio)*width/2, (1-ratio)*height/2,
            (1+ratio)*width/2-1, (1+ratio)*height/2-1)


def in_central_region(pixel, shape, ratio):
    bounds = central_region_bounds(shape, ratio)
    if pixel is None or bounds is None:
        return False
    u, v = pixel
    left, top, right, bottom = bounds
    return left <= u <= right and top <= v <= bottom
