"""Online scoring of executed candidates only. Scores are not calibrated."""
import copy
import json
import math
import os
from pathlib import Path
import tempfile
import threading

MAX_SEEN = 4096

class OnlineScorer:
    """Single background writer; readers see only atomically committed snapshots."""
    def __init__(self, path, feature_count, feature_schema="rgbd_candidate_v1", min_per_class=5, *, load_checkpoint=True):
        if type(feature_count) is not int or not 1 <= feature_count <= 256:
            raise ValueError("invalid feature count")
        if type(min_per_class) is not int or min_per_class < 2 or not feature_schema:
            raise ValueError("invalid configuration")
        self.path = Path(path)
        self.feature_count = feature_count
        self.feature_schema = feature_schema
        self.min_per_class = min_per_class
        self.lock = threading.Lock()
        self.state = {"schema": 1, "feature_count": feature_count,
                      "feature_schema": feature_schema, "version": 0, "arms": {}}
        if load_checkpoint and self.path.exists():
            with self.path.open(encoding="utf-8") as file:
                state = json.load(file)
            if (state.get("schema") != 1 or state.get("feature_count") != feature_count
                    or state.get("feature_schema") != feature_schema
                    or type(state.get("version")) is not int
                    or not isinstance(state.get("arms"), dict)):
                raise ValueError("invalid checkpoint")
            for arm, m in state["arms"].items():
                w, ids = m.get("weights"), m.get("seen")
                if (arm not in ("1", "2") or not isinstance(w, list)
                        or len(w) != feature_count + 1
                        or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 20 for v in w)
                        or any(type(m.get(k)) is not int or m[k] < 0 for k in ("positive", "negative"))
                        or not isinstance(ids, list) or len(ids) > MAX_SEEN
                        or any(not isinstance(s, str) or not s or len(s) > 128 for s in ids)
                        or len(set(ids)) != len(ids)):
                    raise ValueError("invalid checkpoint model")
            self.state = state

    def _arm(self, arm):
        if type(arm) is not int or arm not in (1, 2):
            raise ValueError("arm must be 1 or 2")
        return str(arm)

    def _features(self, features):
        if (not isinstance(features, (list, tuple)) or len(features) != self.feature_count
                or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1 for v in features)):
            raise ValueError("features must be finite normalized values in [-1, 1]")
        return [float(v) for v in features] + [1.0]

    @staticmethod
    def _score(weights, x):
        z = max(-30.0, min(30.0, sum(a*b for a,b in zip(weights, x))))
        return 1.0 / (1.0 + math.exp(-z))

    def status(self, arm):
        model = self.state["arms"].get(self._arm(arm), {})
        return {"version": self.state["version"], "positive": model.get("positive", 0),
                "negative": model.get("negative", 0), "calibrated": False,
                "authorized_for_motion": False}

    def score(self, arm, features):
        key = self._arm(arm)
        x = self._features(features)
        model = self.state["arms"].get(key)
        if not model or min(model["positive"], model["negative"]) < self.min_per_class:
            return None
        return self._score(model["weights"], x)

    def update(self, *, arm, sample_id, features, outcome, verified, executed,
               failure_attributable=False):
        """Only independently verified actual executions; writer thread only.

        Failed attempts require attribution to candidate choice. IDs are
        deduplicated over the latest 4096 accepted events per arm.
        """
        key = self._arm(arm)
        if not isinstance(sample_id, str) or not sample_id or len(sample_id) > 128:
            raise ValueError("invalid sample id")
        if outcome not in ("success", "failure", "unknown"):
            raise ValueError("invalid outcome")
        if any(type(v) is not bool for v in (verified, executed, failure_attributable)):
            raise ValueError("invalid evidence flags")
        if outcome == "unknown" or not verified or not executed or (outcome == "failure" and not failure_attributable):
            return False
        x = self._features(features)
        with self.lock:
            state = copy.deepcopy(self.state)
            model = state["arms"].setdefault(key, {"weights": [0.0] * len(x),
                         "positive": 0, "negative": 0, "seen": []})
            if sample_id in model["seen"]:
                return False
            error = (1.0 if outcome == "success" else 0.0) - self._score(model["weights"], x)
            model["weights"] = [max(-20.0, min(20.0, w + max(-0.04, min(0.04, 0.04*error*v))))
                                for w,v in zip(model["weights"], x)]
            model["positive" if outcome == "success" else "negative"] += 1
            model["seen"].append(sample_id)
            del model["seen"][:-MAX_SEEN]
            state["version"] += 1
            self._save(state)
            self.state = state
        return True

    def _save(self, state):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix=".scorer-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(state, file, separators=(",", ":"), allow_nan=False)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except BaseException:
            try:
                os.unlink(temp)
            except FileNotFoundError:
                pass
            raise
