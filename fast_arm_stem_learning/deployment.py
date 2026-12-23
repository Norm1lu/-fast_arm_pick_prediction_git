"""Validate and atomically install the shared camera-frame fallback model."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .point3d import PointCloudRegressor
from .group_point3d import GroupPointCloudRegressor, SCHEMA as GROUP_SCHEMA, CHANNELS


def deploy_checkpoint(candidate, target, backup):
    """Install a loadable shared model, preserving the exact prior checkpoint."""
    candidate, target, backup = map(Path, (candidate, target, backup))
    payload = candidate.read_bytes()
    state = json.loads(payload)
    anchor = np.array([0., 0., .3], dtype=np.float64)
    if state.get('schema') == GROUP_SCHEMA:
        model = GroupPointCloudRegressor(candidate)
        if model.predict(np.zeros((24, CHANNELS), dtype=np.float32), anchor) is None:
            raise ValueError('Group model failed camera-frame inference validation')
    else:
        if state.get('arms', {}).get('1') != state.get('arms', {}).get('2'):
            raise ValueError('Cannot deploy different models for the two cameras')
        if not isinstance(state.get('arms', {}).get('1'), dict):
            raise ValueError('Shared camera model is missing')
        model = PointCloudRegressor(candidate)
        points = np.zeros((24, model.channels), dtype=np.float32)
        p1, p2 = (model.predict(arm, points, anchor) for arm in (1, 2))
        if (p1 is None or p2 is None or
                not np.allclose(p1['point_camera_m'], p2['point_camera_m'])):
            raise ValueError('Shared model failed camera-frame inference validation')
    prior = target.read_bytes() if target.exists() else None
    if prior is not None:
        with backup.open('xb') as out:
            out.write(prior)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.stem-model-', delete=False) as out:
            temporary = Path(out.name)
            out.write(payload)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return dict(deployed_path=str(target), sha256=hashlib.sha256(payload).hexdigest(),
                previous_sha256=hashlib.sha256(prior).hexdigest() if prior is not None else None,
                previous_checkpoint=str(backup) if prior is not None else None)
