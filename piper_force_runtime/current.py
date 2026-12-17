"""Hardware-free streaming inference for the frozen filtered-current model."""

import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np

from piper_force_runtime import dynamic, gravity as gravity_module


TARGET = "causal_median5_ema0.2_current"


class CurrentFilter:
    """Exactly the same first-sample initialization and filter as training."""

    def __init__(self) -> None:
        self.history: deque = deque(maxlen=5)
        self.state: np.ndarray | None = None

    def update(self, current: np.ndarray) -> np.ndarray:
        if current.shape != (6,) or not np.isfinite(current).all():
            raise ValueError("Expected six finite currents")
        self.history.append(current.copy())
        if self.state is None:
            self.state = current.copy()
        self.state += 0.2 * (np.median(np.asarray(self.history), axis=0) - self.state)
        return self.state.copy()


class FilteredPredictor:
    """Emit the centre of a five-sample window after two samples of delay.

    At 100 Hz this adds ~20 ms to observation, NOT to the teleop target.
    The centre derivatives match two np.gradient calls on the full trajectory
    at interior samples, including nonuniform sample spacing. No acceleration
    is fabricated at segment boundaries. Raw snapshots are saved separately.
    """

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path.resolve(strict=True)
        data = self.model_path.read_bytes()
        self.digest = hashlib.sha256(data).hexdigest()
        self.document = json.loads(data)
        if self.document.get("training_target") != TARGET:
            raise ValueError("必须指定滤波目标模型，不能使用原始电流目标模型")
        if self.document.get("output_unit") != "A" or self.document.get("input_q_unit") != "degree":
            raise ValueError("模型单位不兼容")
        self.models = self.document["models"]
        if [item["joint"] for item in self.models] != list(range(1, 7)):
            raise ValueError("模型必须按 J1～J6 排列")
        for item in self.models:
            if item["feature_names"] != dynamic.feature_names(item["kind"]):
                raise ValueError("模型特征顺序不兼容")
        source = gravity_module
        self.gravity = source.PiperQuasistaticGravityModel()
        self.limits = np.asarray(source.PIPER_JOINT_LIMITS_DEGREES)
        self.filter = CurrentFilter()
        self.window: deque = deque(maxlen=5)
        self.last_time: float | None = None
        self.segment: object = None
        self.epoch = 0

    def reset(self) -> None:
        """End a discontinuity; the next accepted sample starts a new epoch."""
        self.window.clear()
        self.filter = CurrentFilter()
        self.last_time = None
        self.segment = None

    def update(self, row: dict) -> dict | None:
        stamp = float(row["sample_monotonic_s"])
        q = np.rad2deg([row[f"q_{j}_rad"] for j in range(1, 7)])
        current = np.asarray([row[f"current_{j}_A"] for j in range(1, 7)])
        if not np.isfinite(stamp) or not np.isfinite(q).all():
            raise ValueError("Nonfinite timestamp/angles")
        if self.last_time is not None and stamp <= self.last_time:
            raise ValueError("Timestamp is not strictly increasing")
        segment = row.get("segment", 1)
        if segment != self.segment or (self.last_time is not None and stamp - self.last_time > 0.05):
            self.window.clear()
            self.filter = CurrentFilter()
            self.epoch += 1
        self.last_time, self.segment = stamp, segment
        self.window.append((stamp, q, current, self.filter.update(current)))
        if len(self.window) < 5:
            return None
        times = np.array([item[0] for item in self.window])
        angles = np.array([item[1] for item in self.window])
        velocity = np.gradient(angles, times, axis=0, edge_order=1)
        acceleration = np.gradient(velocity, times, axis=0, edge_order=1)
        centre_t, centre_q, raw, filtered = self.window[2]
        gravity_q = np.clip(centre_q, self.limits[:, 0], self.limits[:, 1])
        gravity = np.asarray(self.gravity.holding_torques_nm(gravity_q))
        prediction = []
        for item in self.models:
            x = dynamic.make_features(centre_q[None], velocity[2:3], acceleration[2:3],
                                      gravity[None], item["kind"])
            prediction.append(float(dynamic.predict(x, item)[0]))
        predicted = np.array(prediction)
        if not np.isfinite(predicted).all():
            raise ValueError("Nonfinite model prediction")
        return {
            "sample_monotonic_s": centre_t, "available_monotonic_s": stamp,
            "algorithm_delay_s": stamp - centre_t, "filter_epoch": self.epoch,
            "segment": segment, "q_deg": centre_q.tolist(),
            "velocity_deg_s": velocity[2].tolist(),
            "acceleration_deg_s2": acceleration[2].tolist(),
            "raw_current_A": raw.tolist(), "filtered_current_A": filtered.tolist(),
            "predicted_filtered_current_A": prediction,
            "filtered_residual_A": (filtered - predicted).tolist(),
            "raw_minus_filtered_prediction_A": (raw - predicted).tolist(),
            "gravity_input_clipped": bool(np.any(gravity_q != centre_q)),
        }
