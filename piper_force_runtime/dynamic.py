"""Frozen numerical prediction functions from piper_dynamic_current_baseline."""

import numpy as np


def feature_names(kind: str) -> list[str]:
    names = [f"gravity_{j}" for j in range(1, 7)]
    names += [f"sin_q_{j}" for j in range(1, 7)] + [f"cos_q_{j}" for j in range(1, 7)]
    if kind in {"gravity_pose_velocity", "gravity_pose_dynamic"}:
        names += [f"dq_{j}" for j in range(1, 7)] + [f"abs_dq_{j}" for j in range(1, 7)]
    if kind == "gravity_pose_dynamic":
        names += [f"ddq_{j}" for j in range(1, 7)] + [f"dq_absdq_{j}" for j in range(1, 7)]
    return names


def make_features(q: np.ndarray, velocity: np.ndarray, acceleration: np.ndarray,
                  gravity: np.ndarray, kind: str) -> np.ndarray:
    result = [gravity, np.sin(np.radians(q)), np.cos(np.radians(q))]
    if kind in {"gravity_pose_velocity", "gravity_pose_dynamic"}:
        result.extend((velocity, np.abs(velocity)))
    if kind == "gravity_pose_dynamic":
        result.extend((acceleration, velocity * np.abs(velocity)))
    if kind not in {"gravity_pose", "gravity_pose_velocity", "gravity_pose_dynamic"}:
        raise ValueError(f"Unknown dynamic model kind: {kind}")
    return np.concatenate(result, axis=1)


def predict(x: np.ndarray, model: dict) -> np.ndarray:
    active = np.array(model["active"], dtype=bool)
    z = (x[:, active] - np.array(model["center"])[active]) / np.array(model["scale"])[active]
    return model["offset_A"] + z @ np.array(model["coefficient"])
