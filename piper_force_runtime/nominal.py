"""Offline nominal base-frame force features for PiPER contact schema v2.

This module performs only deterministic numerical calculations. It never opens
CAN, instantiates a robot SDK object, or sends a robot command.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import math

import numpy as np

from piper_force_runtime.config import ForceFeaturesConfig

_JOINT_LIMITS_RAD = np.deg2rad(
    np.asarray(
        (
            (-150.0, 150.0),
            (0.0, 180.0),
            (-170.0, 0.0),
            (-100.0, 100.0),
            (-70.0, 70.0),
            (-120.0, 120.0),
        ),
        dtype=np.float64,
    )
)
_JOINT_SPECS = (
    ((0.0, 0.0, 0.123), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (1.5708, -0.1359, -3.1416), (0.0, 0.0, 1.0)),
    ((0.28503, 0.0, 0.0), (0.0, 0.0, -1.7939), (0.0, 0.0, 1.0)),
    ((-0.021984, -0.25075, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.000088259, -0.091, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
)


@dataclasses.dataclass(frozen=True)
class NominalForceEstimate:
    """Auditable result of the frozen current-residual/Jacobian solve."""

    estimated_force_base_n: tuple[float, float, float]
    force_valid: bool
    jacobian_quality: float
    jacobian_quality_valid: bool
    normalized_condition_number: float | None
    minimum_normalized_singular_value: float | None
    nominal_joint_residual_torque_nm: tuple[float, ...]
    reason: str


def piper_link6_jacobian(
    joint_positions_rad: Sequence[float],
    *,
    reference_offset_link6_m: Sequence[float],
) -> np.ndarray:
    """Return the 6x6 geometric Jacobian at a link6-frame reference point."""
    joints = np.asarray(joint_positions_rad, dtype=np.float64)
    offset = np.asarray(reference_offset_link6_m, dtype=np.float64)
    if joints.shape != (6,) or not np.isfinite(joints).all():
        raise ValueError("joint_positions_rad must contain six finite values")
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("reference_offset_link6_m must contain three finite values")
    if np.any(joints < _JOINT_LIMITS_RAD[:, 0]) or np.any(joints > _JOINT_LIMITS_RAD[:, 1]):
        raise ValueError("Joint position is outside the frozen standard PiPER URDF limits")

    parent = np.eye(4, dtype=np.float64)
    origins: list[np.ndarray] = []
    axes: list[np.ndarray] = []
    for (origin_xyz, origin_rpy, axis), joint_angle in zip(_JOINT_SPECS, joints, strict=True):
        joint_transform = parent @ _origin_transform(origin_xyz, origin_rpy)
        origins.append(joint_transform[:3, 3].copy())
        axis_array = np.asarray(axis, dtype=np.float64)
        axes.append(joint_transform[:3, :3] @ axis_array)
        parent = joint_transform @ _axis_angle_transform(axis_array, float(joint_angle))

    point_base = parent[:3, 3] + parent[:3, :3] @ offset
    linear = np.column_stack(
        [np.cross(axis, point_base - origin) for axis, origin in zip(axes, origins, strict=True)]
    )
    angular = np.column_stack(axes)
    return np.vstack((linear, angular))


def estimate_nominal_force_base(
    current_residual_a: Sequence[float],
    *,
    joint_positions_rad: Sequence[float],
    feedback_valid: bool,
    solver_success: bool,
    config: ForceFeaturesConfig,
    reference_offset_link6_m: Sequence[float] = (0.0, 0.0, 0.0),
) -> NominalForceEstimate:
    """Map filtered residual current to a nominal force at link6 origin.

    The sign convention matches the audited solver:
    ``J.T @ wrench_environment_on_robot = -extra_motor_drive_torque``.
    """
    residual = np.asarray(current_residual_a, dtype=np.float64)
    zero_torque = (0.0,) * 6
    if residual.shape != (6,) or not np.isfinite(residual).all():
        return _invalid_estimate(reason="nonfinite_or_malformed_current_residual", torque=zero_torque)
    drive = residual * np.asarray(config.torque_per_amp_nm_per_a, dtype=np.float64)
    torque = tuple(float(value) for value in drive)
    try:
        jacobian = piper_link6_jacobian(
            joint_positions_rad,
            reference_offset_link6_m=reference_offset_link6_m,
        )
    except ValueError:
        return _invalid_estimate(reason="invalid_joint_geometry", torque=torque)

    return solve_nominal_force_from_jacobian(
        residual,
        jacobian_base=jacobian,
        feedback_valid=feedback_valid,
        solver_success=solver_success,
        config=config,
    )


def solve_nominal_force_from_jacobian(
    current_residual_a: Sequence[float],
    *,
    jacobian_base: np.ndarray,
    feedback_valid: bool,
    solver_success: bool,
    config: ForceFeaturesConfig,
) -> NominalForceEstimate:
    """Solve v2 features from an explicitly base-frame 6x6 Jacobian."""
    residual = np.asarray(current_residual_a, dtype=np.float64)
    zero_torque = (0.0,) * 6
    if residual.shape != (6,) or not np.isfinite(residual).all():
        return _invalid_estimate(reason="nonfinite_or_malformed_current_residual", torque=zero_torque)
    drive = residual * np.asarray(config.torque_per_amp_nm_per_a, dtype=np.float64)
    torque = tuple(float(value) for value in drive)
    jacobian = np.asarray(jacobian_base, dtype=np.float64)
    if jacobian.shape != (6, 6) or not np.isfinite(jacobian).all():
        return _invalid_estimate(reason="nonfinite_or_malformed_jacobian", torque=torque)

    normalized = jacobian.copy()
    normalized[:3] /= config.length_scale_m
    matrix = normalized.T
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    sigma_min = float(singular_values[-1])
    if sigma_min <= 0.0:
        return _invalid_estimate(
            reason="singular_jacobian",
            torque=torque,
            sigma_min=sigma_min,
        )
    condition = float(singular_values[0] / sigma_min)
    quality = math.log1p(condition)
    numerical_valid = (
        sigma_min >= config.min_normalized_singular_value
        and condition <= config.condition_limit
    )
    force_valid = bool(feedback_valid and solver_success and numerical_valid)
    if not force_valid:
        if not feedback_valid:
            reason = "feedback_invalid"
        elif not solver_success:
            reason = "solver_failed"
        else:
            reason = "singular_or_ill_conditioned"
        return _invalid_estimate(
            reason=reason,
            torque=torque,
            quality=quality,
            condition=condition,
            sigma_min=sigma_min,
            quality_valid=True,
        )

    try:
        wrench = np.linalg.solve(matrix, -drive)
    except np.linalg.LinAlgError:
        return _invalid_estimate(
            reason="linear_solve_failed",
            torque=torque,
            quality=quality,
            condition=condition,
            sigma_min=sigma_min,
            quality_valid=True,
        )
    wrench[:3] /= config.length_scale_m
    if not np.isfinite(wrench).all():
        return _invalid_estimate(
            reason="nonfinite_force_solution",
            torque=torque,
            quality=quality,
            condition=condition,
            sigma_min=sigma_min,
            quality_valid=True,
        )
    return NominalForceEstimate(
        estimated_force_base_n=tuple(float(value) for value in wrench[:3]),
        force_valid=True,
        jacobian_quality=quality,
        jacobian_quality_valid=True,
        normalized_condition_number=condition,
        minimum_normalized_singular_value=sigma_min,
        nominal_joint_residual_torque_nm=torque,
        reason="nominal_force_estimate_only",
    )


def append_force_features(
    base_values: Sequence[float],
    base_feature_valid: Sequence[bool],
    *,
    estimate: NominalForceEstimate,
) -> tuple[tuple[float, ...], tuple[bool, ...]]:
    """Append the five v2 channels with invalid force represented at center."""
    if len(base_values) != 40 or len(base_feature_valid) != 40:
        raise ValueError("v2 augmentation requires one complete 40-D v1 feature row")
    force = estimate.estimated_force_base_n if estimate.force_valid else (0.0, 0.0, 0.0)
    values = (*base_values, *force, float(estimate.force_valid), estimate.jacobian_quality)
    valid = (
        *base_feature_valid,
        *(estimate.force_valid for _ in range(3)),
        True,
        estimate.jacobian_quality_valid,
    )
    return tuple(float(value) for value in values), tuple(bool(value) for value in valid)


def _invalid_estimate(
    *,
    reason: str,
    torque: tuple[float, ...],
    quality: float = 0.0,
    condition: float | None = None,
    sigma_min: float | None = None,
    quality_valid: bool = False,
) -> NominalForceEstimate:
    return NominalForceEstimate(
        estimated_force_base_n=(0.0, 0.0, 0.0),
        force_valid=False,
        jacobian_quality=quality,
        jacobian_quality_valid=quality_valid,
        normalized_condition_number=condition,
        minimum_normalized_singular_value=sigma_min,
        nominal_joint_residual_torque_nm=torque,
        reason=reason,
    )


def _origin_transform(
    xyz_m: Sequence[float],
    rpy_rad: Sequence[float],
) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _rotation_from_rpy(*rpy_rad)
    transform[:3, 3] = np.asarray(xyz_m, dtype=np.float64)
    return transform


def _rotation_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cos_roll, sin_roll = math.cos(roll), math.sin(roll)
    cos_pitch, sin_pitch = math.cos(pitch), math.sin(pitch)
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    rotation_x = np.asarray(
        ((1.0, 0.0, 0.0), (0.0, cos_roll, -sin_roll), (0.0, sin_roll, cos_roll)),
        dtype=np.float64,
    )
    rotation_y = np.asarray(
        ((cos_pitch, 0.0, sin_pitch), (0.0, 1.0, 0.0), (-sin_pitch, 0.0, cos_pitch)),
        dtype=np.float64,
    )
    rotation_z = np.asarray(
        ((cos_yaw, -sin_yaw, 0.0), (sin_yaw, cos_yaw, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    return rotation_z @ rotation_y @ rotation_x


def _axis_angle_transform(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    unit_axis = axis / np.linalg.norm(axis)
    x_value, y_value, z_value = unit_axis
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)
    one_minus_cosine = 1.0 - cosine
    rotation = np.asarray(
        (
            (
                cosine + x_value * x_value * one_minus_cosine,
                x_value * y_value * one_minus_cosine - z_value * sine,
                x_value * z_value * one_minus_cosine + y_value * sine,
            ),
            (
                y_value * x_value * one_minus_cosine + z_value * sine,
                cosine + y_value * y_value * one_minus_cosine,
                y_value * z_value * one_minus_cosine - x_value * sine,
            ),
            (
                z_value * x_value * one_minus_cosine - y_value * sine,
                z_value * y_value * one_minus_cosine + x_value * sine,
                cosine + z_value * z_value * one_minus_cosine,
            ),
        ),
        dtype=np.float64,
    )
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    return transform
