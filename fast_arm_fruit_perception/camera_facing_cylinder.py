"""Estimate the camera-facing stem centre from observed mask width and depth.

Both geometry pipelines use this helper after validating fresh depth support.
It proposes a centre offset; the caller retains ownership and quality checks.
"""
import numpy as np


def estimate_silhouette_cylinder_center(component_mask, local_pixels, surface_point,
                                        local_axis, camera_matrix, config):
    """Estimate a visible cylinder's centre from mask half-width and depth.

    The caller must first validate current-frame depth support. This helper
    handles the mask-width proposal shared by sparse and cylinder pipelines.
    """
    import cv2
    invalid={'valid':False}
    mask=np.asarray(component_mask,dtype=np.uint8)
    pixels=np.asarray(local_pixels,dtype=np.float64)
    surface=np.asarray(surface_point,dtype=np.float64)
    axis=np.asarray(local_axis,dtype=np.float64)
    k=np.asarray(camera_matrix,dtype=np.float64)
    if (mask.ndim!=2 or pixels.ndim!=2 or pixels.shape[1:]!=(2,)
            or len(pixels)<3 or surface.shape!=(3,) or axis.shape!=(3,)
            or k.size!=9 or not np.isfinite(pixels).all()
            or not np.isfinite(surface).all() or not np.isfinite(axis).all()
            or not np.isfinite(k).all() or surface[2]<=0
            or np.linalg.norm(axis)<1e-9 or np.linalg.norm(surface)<1e-9):
        return dict(invalid,reason='invalid_silhouette_input')
    axis/=np.linalg.norm(axis)
    distance=cv2.distanceTransform(mask,cv2.DIST_L2,3)
    rounded=np.rint(pixels).astype(int)
    inside=((rounded[:,0]>=0)&(rounded[:,0]<mask.shape[1])
            &(rounded[:,1]>=0)&(rounded[:,1]<mask.shape[0]))
    rounded=rounded[inside]
    if len(rounded)<3:
        return dict(invalid,reason='silhouette_samples_outside_mask')
    radii=distance[rounded[:,1],rounded[:,0]]
    radii=radii[radii>=1.5]
    if len(radii)<3:
        return dict(invalid,reason='insufficient_mask_width_support')
    radius_px=float(np.median(radii))
    width_mad=float(np.median(np.abs(radii-radius_px)))
    if width_mad>max(1.5,.25*radius_px):
        return dict(invalid,reason='unstable_mask_width',
                    mask_radius_px=radius_px,mask_radius_mad_px=width_mad)
    focal=float(np.sqrt(k[0]*k[4]))
    if focal<=0:
        return dict(invalid,reason='invalid_camera_focal_length')
    radius_m=radius_px*surface[2]/focal
    if not config.cylinder_radius_min_m<=radius_m<=config.cylinder_radius_max_m:
        return dict(invalid,reason='silhouette_radius_outside_range',
                    radius_mm=radius_m*1000)
    deeper=surface/np.linalg.norm(surface)
    deeper-=axis*np.dot(deeper,axis)
    norm=float(np.linalg.norm(deeper))
    if norm<.15:
        return dict(invalid,reason='view_almost_parallel_to_axis')
    deeper/=norm
    centre=surface+radius_m*deeper
    return dict(valid=True,reason='camera_facing_silhouette_center',
                point_m=centre.tolist(),axis_away_from_fruit=axis.tolist(),
                radius_mm=radius_m*1000,mask_radius_px=radius_px,
                mask_radius_mad_px=width_mad,mask_samples=len(radii),
                camera_depth_offset_mm=radius_m*norm*1000)
