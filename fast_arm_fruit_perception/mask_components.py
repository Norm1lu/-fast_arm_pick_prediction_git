"""Connected regions for sparse masks, retaining original image coordinates."""
import cv2
import numpy as np


def mask_components(mask):
    """Return OpenCV's labels/stats/centroids while avoiding empty image margins.

    Crop boundaries retain the original two-pixel block alignment used by the
    single-threaded eight-connected labeller. Full-width/height masks use the
    normal path, so the cropped path always has background in every row/column.
    No pixels are downsampled, removed, or added to a component.
    """
    source = mask.view(np.uint8) if mask.dtype == np.bool_ else mask.astype(np.uint8)
    height, width = source.shape
    x, y, w, h = cv2.boundingRect(source)
    if not w or not h:
        return (1, np.zeros((height, width), np.int32),
                np.array([[0, 0, width, height, width*height]], np.int32),
                np.array([[(width-1)/2, (height-1)/2]], np.float64))
    left, top = x & ~1, y & ~1
    right, bottom = min(width, (x+w+1) & ~1), min(height, (y+h+1) & ~1)
    if (right-left >= width or bottom-top >= height
            or (right-left)*(bottom-top) >= width*height//2):
        return cv2.connectedComponentsWithStats(source, connectivity=8)
    n, roi_labels, stats, centroids = cv2.connectedComponentsWithStats(
        source[top:bottom, left:right], connectivity=8)
    labels = np.zeros((height, width), np.int32)
    labels[top:bottom, left:right] = roi_labels
    stats[1:, 0] += left
    stats[1:, 1] += top
    centroids[1:, 0] += left
    centroids[1:, 1] += top
    # Recover exact whole-image background statistics, including skipped margins.
    foreground_area = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    background_area = width*height-int(foreground_area.sum())
    stats[0] = (0, 0, width, height, background_area)
    total_xy = np.array([height*width*(width-1)/2, width*height*(height-1)/2])
    centroids[0] = (total_xy-(centroids[1:]*foreground_area[:, None]).sum(0))/background_area
    return n, labels, stats, centroids
