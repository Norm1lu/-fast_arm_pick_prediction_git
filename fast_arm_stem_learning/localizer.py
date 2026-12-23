"""Independent geometry_weak shadow localizer; output never authorizes motion."""
import copy
import json
import math
from pathlib import Path
import threading
from .scorer import OnlineScorer, MAX_SEEN

class WeakLocalizer:
    def __init__(self, path, feature_count, feature_schema="rgbd_candidate_v1", min_samples=10):
        # Reuse validation and atomic checkpoint writer, but not scorer state.
        self._io = OnlineScorer(path, feature_count, feature_schema, load_checkpoint=False)
        self.path = Path(path)
        self.feature_count = feature_count
        self.feature_schema = feature_schema
        if type(min_samples) is not int or min_samples < 2:
            raise ValueError("invalid sample threshold")
        self.min_samples = min_samples
        self.lock = threading.Lock()
        self.state = {"schema": 2, "feature_count": feature_count, "feature_schema": feature_schema,
                      "version": 0, "arms": {}}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as file:
                state = json.load(file)
            if (state.get("schema") != 2 or state.get("feature_count") != feature_count
                    or state.get("feature_schema") != feature_schema or type(state.get("version")) is not int
                    or not isinstance(state.get("arms"), dict)):
                raise ValueError("invalid localizer checkpoint")
            for arm, model in state["arms"].items():
                weights, ids = model.get("weights"), model.get("seen")
                if (arm not in ("1", "2") or not isinstance(weights, list) or len(weights) != 2
                        or any(not isinstance(row, list) or len(row) != feature_count+1
                               or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 20
                                      for v in row) for row in weights)
                        or type(model.get("count")) is not int or model["count"] < 0
                        or not isinstance(ids, list) or len(ids) > MAX_SEEN
                        or any(not isinstance(s, str) or not s or len(s) > 128 for s in ids)
                        or len(set(ids)) != len(ids)):
                    raise ValueError("invalid localizer model")
            self.state = state

    def status(self, arm):
        m = self.state["arms"].get(self._io._arm(arm), {})
        return {"version": self.state["version"], "geometry_weak_count": m.get("count", 0),
                "source": "geometry_weak", "calibrated": False, "authorized_for_motion": False}

    def predict(self, arm, features):
        x = self._io._features(features)
        m = self.state["arms"].get(self._io._arm(arm))
        if not m or m["count"] < self.min_samples:
            return None
        return [max(-1.0, min(1.0, sum(a*b for a,b in zip(row, x)))) for row in m["weights"]]

    def update(self, *, arm, sample_id, features, center_uv, source, same_frame, association_valid, depth_valid):
        key = self._io._arm(arm)
        if not isinstance(sample_id, str) or not sample_id or len(sample_id) > 128:
            raise ValueError("invalid sample id")
        if source != "geometry_weak":
            raise ValueError("source must be geometry_weak")
        if any(type(v) is not bool for v in (same_frame, association_valid, depth_valid)):
            raise ValueError("evidence flags must be booleans")
        if not (same_frame and association_valid and depth_valid):
            return False
        x = self._io._features(features)
        if (not isinstance(center_uv, (list, tuple)) or len(center_uv) != 2
                or any(type(v) not in (float, int) or not math.isfinite(v) or abs(v) > 1 for v in center_uv)):
            raise ValueError("center_uv must be normalized in [-1, 1]")
        with self.lock:
            state = copy.deepcopy(self.state)
            m = state["arms"].setdefault(key, {"weights": [[0.0]*len(x), [0.0]*len(x)],
                                              "count": 0, "seen": []})
            if sample_id in m["seen"]:
                return False
            for row, target in zip(m["weights"], center_uv):
                error = max(-1.0, min(1.0, target - sum(a*b for a,b in zip(row, x))))
                for i,v in enumerate(x):
                    row[i] = max(-20.0, min(20.0, row[i] + 0.01 * error * v))
            m["count"] += 1
            m["seen"].append(sample_id)
            del m["seen"][:-MAX_SEEN]
            state["version"] += 1
            self._io._save(state)
            self.state = state
        return True
