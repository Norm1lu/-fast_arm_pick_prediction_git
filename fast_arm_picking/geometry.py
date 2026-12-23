"""Metre-based geometry for ee_link / arm*_tcp poses in chassis metres."""
from dataclasses import dataclass
import math
import numpy as np


def vector(value, length=3):
    result = np.asarray(value, dtype=float)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"Expected {length} finite coordinates")
    return result


def unit(value):
    result = vector(value)
    length = float(np.linalg.norm(result))
    if length < 1e-8:
        raise ValueError("Direction has zero length")
    return result / length


def quaternion(value):
    result = vector(value, 4)
    norm = float(np.linalg.norm(result))
    if abs(norm - 1.0) > 0.01:
        raise ValueError("Quaternion must be normalized (xyzw)")
    return result / norm


def rotation(q):
    x, y, z, w = quaternion(q)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def matrix_quaternion(m):
    """Quaternion of a rotation matrix. The eigenproblem avoids 180-degree branches."""
    k = np.array([
        [m[0,0]-m[1,1]-m[2,2], m[0,1]+m[1,0], m[0,2]+m[2,0], m[2,1]-m[1,2]],
        [m[0,1]+m[1,0], m[1,1]-m[0,0]-m[2,2], m[1,2]+m[2,1], m[0,2]-m[2,0]],
        [m[0,2]+m[2,0], m[1,2]+m[2,1], m[2,2]-m[0,0]-m[1,1], m[1,0]-m[0,1]],
        [m[2,1]-m[1,2], m[0,2]-m[2,0], m[1,0]-m[0,1], np.trace(m)],
    ]) / 3.0
    _, eigenvectors = np.linalg.eigh(k)
    q = eigenvectors[:, -1]
    return q if q[3] >= 0 else -q


def tool_quaternion(forward, stem=None):
    z = unit(forward)
    y = unit(stem) if stem is not None else np.array([0., 0., 1.])
    y = y - z * np.dot(y, z)
    if np.linalg.norm(y) < 0.1:
        if stem is not None:
            raise ValueError("Stem is parallel to approach; cannot align cutter")
        y = np.array([0., 1., 0.]) - z * z[1]
    y = unit(y)
    x = unit(np.cross(y, z))
    return matrix_quaternion(np.column_stack((x, y, z)))


def yaw_toward(orientation, target_xy, origin_xy):
    """Yaw ee_link about world vertical so its +X faces the target in XY.

    Keeps the measured tilt. Look/cut offsets use ee_link +X; yaw therefore
    aligns the horizontal projection of +X with the target heading.
    """
    current = rotation(orientation)
    heading = np.array([target_xy[0]-origin_xy[0], target_xy[1]-origin_xy[1], 0.])
    forward = np.array([current[0, 0], current[1, 0], 0.])
    if np.linalg.norm(forward) < 1e-3:
        forward = np.array([current[0, 2], current[1, 2], 0.])
    if np.linalg.norm(heading) < 1e-6 or np.linalg.norm(forward) < 1e-6:
        return quaternion(orientation)
    heading, forward = heading/np.linalg.norm(heading), forward/np.linalg.norm(forward)
    yaw = math.atan2(forward[0]*heading[1]-forward[1]*heading[0], float(np.dot(forward, heading)))
    turn = np.array([[math.cos(yaw), -math.sin(yaw), 0.],
                     [math.sin(yaw), math.cos(yaw), 0.],
                     [0., 0., 1.]])
    return matrix_quaternion(turn @ current)


def base_radial_orientation(orientation, target, base, tcp_from_ee=None):
    """Level ee_link +X and point it along world XY from base to target.

    tcp_from_ee maps ee_link coordinates into TCP coordinates. The shortest
    rotation taking the actual ee +X to the heading avoids an arbitrary twist
    about that axis; a 180-degree reversal uses the current ee +Y as its axis.
    """
    target = vector(target)
    base = vector(base)
    current = rotation(orientation)
    relative = np.eye(3) if tcp_from_ee is None else np.asarray(tcp_from_ee, dtype=float)
    if (relative.shape != (3, 3) or not np.isfinite(relative).all()
            or not np.allclose(relative.T @ relative, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(relative), 1., atol=1e-6)):
        raise ValueError('Invalid TCP-from-ee rotation')
    heading = np.array([target[0]-base[0], target[1]-base[1], 0.])
    heading_length = float(np.linalg.norm(heading))
    if heading_length < 1e-6:
        raise ValueError('Base and target have no horizontal separation')
    heading /= heading_length
    ee_world = current @ relative
    forward = ee_world[:, 0]
    cross = np.cross(forward, heading)
    cosine = float(np.clip(np.dot(forward, heading), -1., 1.))
    sine = float(np.linalg.norm(cross))
    if sine < 1e-12:
        if cosine < 0.:
            # A 180-degree reversal has no unique shortest rotation: retain Y.
            axis = ee_world[:, 1]
            turn = 2. * np.outer(axis, axis) - np.eye(3)
        else:
            turn = np.eye(3)
    else:
        # Normalising the axis avoids loss of precision near 180 degrees.
        x, y, z = cross / sine
        skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        turn = np.eye(3) + sine * skew + (1. - cosine) * (skew @ skew)
    return matrix_quaternion(turn @ current)


@dataclass(frozen=True)
class Pose:
    xyz: tuple
    xyzw: tuple

    def __post_init__(self):
        vector(self.xyz)
        quaternion(self.xyzw)


def stem_cut_pose(stem_point, orientation, height, forward_offset=0.):
    """Offset a stem point along world +Z and the cutting tool's +X."""
    xyz = (vector(stem_point) + np.array([0., 0., height])
           + forward_offset * rotation(orientation)[:, 0])
    return Pose(tuple(xyz), tuple(orientation))


def approach_pose(surface, tcp_origin, distance=0.08, orientation=None):
    """Place ee_link ``distance`` before the surface along ee_link +X.

    ``tcp_origin`` is the current ee_link position in chassis, used only to yaw
    about world vertical toward the surface. The look offset is always the
    body +X of the (yawed) ee_link / arm*_tcp frame.
    """
    surface = vector(surface)
    origin = vector(tcp_origin)
    if orientation is None:
        quat = tool_quaternion(unit(surface - origin))
    else:
        quat = yaw_toward(orientation, surface[:2], origin[:2])
    approach_axis = rotation(quat)[:, 0]
    return Pose(tuple(surface - distance * approach_axis), tuple(quat)), approach_axis


def pose_error(actual, target):
    distance = float(np.linalg.norm(vector(actual.xyz) - vector(target.xyz)))
    cosine = float(abs(np.dot(quaternion(actual.xyzw), quaternion(target.xyzw))))
    angle = 2 * math.acos(min(1., cosine))
    return distance, angle


def _yawed_rotation(pose, degrees):
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    return turn @ rotation(pose.xyzw)


def yawed_pose(pose, degrees):
    """Change the tool heading about chassis +Z without moving the TCP."""
    return Pose(pose.xyz, tuple(matrix_quaternion(_yawed_rotation(pose, degrees))))


def rotated_stem_view(point, nominal, degrees, config):
    """Nominal observation before applying camera-to-TCP calibration."""
    body = _yawed_rotation(nominal, degrees)
    start = vector(point) - config['approach_distance_m'] * body[:, 0] + [0., 0., config['look_height_m']]
    return Pose(tuple(start), tuple(matrix_quaternion(body)))


def local_stem_view_allowed(pose, start):
    distance, angle = pose_error(pose, start)
    return distance <= .050 and angle <= math.radians(15)


def review_toward_selection(point, camera_origin, tcp, camera_offset):
    """Prefer the side that restores the sightline of the selected fruit surface."""
    anchor = vector(point)
    far = (anchor - vector(camera_origin))[:2]
    near = (anchor - vector(tcp.xyz) - rotation(tcp.xyzw) @ vector(camera_offset))[:2]
    # A shallow difference can be due to pose/anchor noise. A 12 degree
    # change only gets closer to the original ray beyond half that angle.
    if min(np.linalg.norm(far), np.linalg.norm(near)) < .01:
        return None
    delta = math.atan2(near[0]*far[1] - near[1]*far[0], near @ far)
    if not math.radians(6.) < abs(delta) < math.pi/2:
        return None
    return -12 if delta < 0. else 12


def camera_aim_pose(fruit, nominal, camera_offset, camera_rotation, *, aim_height=.03,
                    min_distance=.08, max_distance=.30, approach_distance=.08, aim_point=None):
    """Centre the stem view by translation, retaining the admitted wrist heading."""
    fruit = vector(fruit)
    body = rotation(nominal.xyzw)
    offset = body @ vector(camera_offset)
    camera_rotation = np.asarray(camera_rotation, dtype=float)
    if camera_rotation.shape != (3,3) or not np.isfinite(camera_rotation).all():
        raise ValueError('Invalid camera-to-TCP rotation')
    optical = body @ camera_rotation[:,2]
    forward = body[:,0]
    target = fruit + np.array([0., 0., aim_height]) if aim_point is None else vector(aim_point)
    cosine = float(np.dot(optical, forward))
    if cosine < .2 or not 0 < min_distance < max_distance:
        raise ValueError('Camera view is incompatible with the approach direction')
    # Closest point on the optical ray to the original camera position.
    distance = float(np.dot(target-vector(nominal.xyz)-offset, optical))
    clearance_distance = (approach_distance-float(np.dot(fruit-target+offset, forward))) / cosine
    distance = max(distance, clearance_distance, min_distance)
    if not np.isfinite(distance) or distance > max_distance:
        raise ValueError('Centred stem view exceeds the configured camera distance')
    return Pose(tuple(target-distance*optical-offset), nominal.xyzw)


MAX_CAMERA_VIEW_CANDIDATES = 20


def camera_aim_candidates(fruit, nominal, camera_offset, camera_rotation, *, current_tcp,
                          aim_height=.03, min_distance=.08, max_distance=.30,
                          approach_distance=.08, aim_point=None):
    """Bounded centred views along the measured camera optical axis.

    Preserve the caller's complete wrist orientation and aim point. The first
    candidate is the existing closest-ray choice; next try the range midpoint
    before preserving the current TCP height, which can leave a much longer
    cutting approach when the first view is below the slide range. Then
    subdivide the clearance-limited optical interval from coarse to fine.
    This covers the height/radial-distance tradeoff missed by those three
    guesses, without moving the aim point or adding a Cartesian correction.
    These are geometric candidates, not reachability/collision certificates;
    the caller still applies one shared planning deadline and full checks.
    """
    fruit = vector(fruit)
    body = rotation(nominal.xyzw)
    offset = body @ vector(camera_offset)
    camera_rotation = np.asarray(camera_rotation, dtype=float)
    if (camera_rotation.shape != (3, 3) or not np.isfinite(camera_rotation).all()
            or not np.allclose(camera_rotation.T @ camera_rotation, np.eye(3), atol=1e-6, rtol=0.)
            or not np.isclose(np.linalg.det(camera_rotation), 1., atol=1e-6, rtol=0.)):
        raise ValueError('Invalid camera-to-TCP rotation')
    optical, forward = body @ camera_rotation[:, 2], body[:, 0]
    target = fruit + np.array([0., 0., aim_height]) if aim_point is None else vector(aim_point)
    cosine = float(np.dot(optical, forward))
    if (not np.isfinite([aim_height, min_distance, max_distance, approach_distance]).all()
            or cosine < .2 or not 0. < min_distance < max_distance):
        raise ValueError('Camera view is incompatible with the approach direction')
    clearance_distance = (approach_distance-float(np.dot(fruit-target+offset, forward))) / cosine
    lower = max(float(min_distance), clearance_distance)
    preferred = max(float(np.dot(target-vector(nominal.xyz)-offset, optical)), lower)
    distances = [preferred, .5 * (min_distance+max_distance)]
    if abs(float(optical[2])) > 1e-9:
        distances.append(float((target[2]-offset[2]-vector(current_tcp.xyz)[2]) / optical[2]))
    # At most 17 grid nodes plus the three preferences. The same deterministic
    # subdivision applies to either camera; there is no model-specific height
    # constant or target-specific fixture adjustment here.
    if lower <= max_distance:
        for level in range(1, 5):
            denominator = 2 ** level
            distances.extend(lower + (max_distance-lower) * i / denominator
                             for i in range(1, denominator, 2))
        distances.extend((lower, max_distance))
    selected = []
    for distance in distances:
        if not np.isfinite(distance) or not lower <= distance <= max_distance:
            continue
        if any(abs(distance-old) <= 1e-9 for old in selected):
            continue
        selected.append(distance)
    if len(selected) > MAX_CAMERA_VIEW_CANDIDATES:
        raise AssertionError('Camera view subdivision exceeded its bounded search contract')
    if not selected:
        raise ValueError('No centred stem view satisfies the configured distance and approach clearance')
    return tuple(Pose(tuple(target-d*optical-offset), nominal.xyzw) for d in selected)
