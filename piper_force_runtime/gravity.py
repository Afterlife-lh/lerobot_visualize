"""Quasi-static gravity model for the standard AgileX Piper arm.

This module intentionally performs no CAN I/O and sends no robot commands.  It
only predicts the joint torques required to hold a measured pose against
gravity.  Geometry, link masses, and centers of mass are transcribed from the
standard ``piper_description.urdf`` on the ``noetic`` branch of the official
``agilexrobotics/piper_ros`` repository.

The configured tool payload replaces the stock gripper inertial model.  The
default represents the user's complete J6-mounted assembly: stock gripper,
wrist camera, and mounting bracket.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

STANDARD_PIPER_URDF_URL: str = (
    "https://github.com/agilexrobotics/piper_ros/blob/noetic/"
    "src/piper_description/urdf/piper_description.urdf"
)
STANDARD_GRAVITY_M_S2: float = 9.80665
PIPER_JOINT_LIMITS_DEGREES: tuple[tuple[float, float], ...] = (
    (-150.0, 150.0),
    (0.0, 180.0),
    (-170.0, 0.0),
    (-100.0, 100.0),
    (-70.0, 70.0),
    (-120.0, 120.0),
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ToolPayload:
    """Mass properties needed for quasi-static gravity compensation.

    ``center_from_joint6_m`` is expressed in the rotating ``link6`` frame.
    The default positive-Z direction follows the outward J6 axis in the
    official URDF.
    """

    mass_kg: float
    center_from_joint6_m: tuple[float, float, float]

    def __post_init__(self) -> None:
        if not math.isfinite(self.mass_kg) or self.mass_kg < 0.0:
            raise ValueError("Tool payload mass must be finite and non-negative")
        if len(self.center_from_joint6_m) != 3:
            raise ValueError("Tool payload center must contain exactly three coordinates")
        if not all(math.isfinite(value) for value in self.center_from_joint6_m):
            raise ValueError("Tool payload center coordinates must be finite")


DEFAULT_TOOL_PAYLOAD: ToolPayload = ToolPayload(
    mass_kg=0.6,
    center_from_joint6_m=(0.0, 0.0, 0.04),
)


@dataclass(frozen=True)
class _JointSpec:
    name: str
    origin_xyz_m: tuple[float, float, float]
    origin_rpy_rad: tuple[float, float, float]
    axis: tuple[float, float, float]


@dataclass(frozen=True)
class _LinkMassSpec:
    name: str
    mass_kg: float
    center_of_mass_m: tuple[float, float, float]


_JOINT_SPECS: tuple[_JointSpec, ...] = (
    _JointSpec("joint1", (0.0, 0.0, 0.123), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    _JointSpec("joint2", (0.0, 0.0, 0.0), (1.5708, -0.1359, -3.1416), (0.0, 0.0, 1.0)),
    _JointSpec("joint3", (0.28503, 0.0, 0.0), (0.0, 0.0, -1.7939), (0.0, 0.0, 1.0)),
    _JointSpec("joint4", (-0.021984, -0.25075, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    _JointSpec("joint5", (0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    _JointSpec("joint6", (0.000088259, -0.091, 0.0), (1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
)

_LINK_MASS_SPECS: tuple[_LinkMassSpec, ...] = (
    _LinkMassSpec(
        "link1",
        0.71,
        (0.000121504734057468, 0.000104632162460536, -0.00438597309559853),
    ),
    _LinkMassSpec(
        "link2",
        1.17,
        (0.198666145229743, -0.010926924140076, 0.00142121714502687),
    ),
    _LinkMassSpec(
        "link3",
        0.5,
        (-0.0202737662122021, -0.133914995944595, -0.000458682652737356),
    ),
    _LinkMassSpec(
        "link4",
        0.38,
        (-0.0000966635791618542, 0.000876064475651083, -0.00496880904640868),
    ),
    _LinkMassSpec(
        "link5",
        0.383,
        (-0.0000410554118924211, -0.0566486692356075, -0.0037205791677906),
    ),
    _LinkMassSpec(
        "link6",
        0.007,
        (-0.0000882590762930069, 0.0000090598378529832, -0.002),
    ),
)


class PiperQuasistaticGravityModel:
    """Predict holding torque for the standard six-axis Piper mechanism."""

    def __init__(
        self,
        payload: ToolPayload = DEFAULT_TOOL_PAYLOAD,
        *,
        gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    ) -> None:
        if not math.isfinite(gravity_m_s2) or gravity_m_s2 <= 0.0:
            raise ValueError("Gravity magnitude must be finite and positive")
        self.payload: ToolPayload = payload
        self.gravity_m_s2: float = gravity_m_s2

    def holding_torques_nm(self, joint_positions_degrees: Sequence[float]) -> FloatArray:
        """Return actuator torques required to hold a pose against gravity.

        Positive torque follows each URDF joint axis.  The returned value is
        the compensation torque, which has the opposite sign to the
        generalized force applied by gravity.
        """

        joint_radians = _validated_joint_radians(joint_positions_degrees)
        link_transforms, joint_origins, joint_axes = _forward_kinematics(joint_radians)
        gravity_force_per_kg = np.array(
            [0.0, 0.0, -self.gravity_m_s2],
            dtype=np.float64,
        )
        gravity_generalized_force = np.zeros(6, dtype=np.float64)

        for link_index, (link, transform) in enumerate(zip(_LINK_MASS_SPECS, link_transforms, strict=True)):
            center_world = _transform_point(transform, link.center_of_mass_m)
            _accumulate_body_gravity(
                gravity_generalized_force,
                joint_origins,
                joint_axes,
                ancestor_count=link_index + 1,
                center_world=center_world,
                mass_kg=link.mass_kg,
                gravity_force_per_kg=gravity_force_per_kg,
            )

        payload_center_world = _transform_point(
            link_transforms[-1],
            self.payload.center_from_joint6_m,
        )
        _accumulate_body_gravity(
            gravity_generalized_force,
            joint_origins,
            joint_axes,
            ancestor_count=6,
            center_world=payload_center_world,
            mass_kg=self.payload.mass_kg,
            gravity_force_per_kg=gravity_force_per_kg,
        )
        return -gravity_generalized_force

    def gravitational_potential_energy_j(
        self,
        joint_positions_degrees: Sequence[float],
    ) -> float:
        """Return potential energy for model verification and diagnostics."""

        joint_radians = _validated_joint_radians(joint_positions_degrees)
        link_transforms, _, _ = _forward_kinematics(joint_radians)
        weighted_height_kg_m = 0.0
        for link, transform in zip(_LINK_MASS_SPECS, link_transforms, strict=True):
            weighted_height_kg_m += (
                link.mass_kg
                * _transform_point(
                    transform,
                    link.center_of_mass_m,
                )[2]
            )
        weighted_height_kg_m += (
            self.payload.mass_kg
            * _transform_point(
                link_transforms[-1],
                self.payload.center_from_joint6_m,
            )[2]
        )
        return self.gravity_m_s2 * weighted_height_kg_m


def _validated_joint_radians(joint_positions_degrees: Sequence[float]) -> FloatArray:
    positions = np.asarray(joint_positions_degrees, dtype=np.float64)
    if positions.shape != (6,):
        raise ValueError(f"Expected six Piper joint positions, received shape {positions.shape}")
    if not np.all(np.isfinite(positions)):
        raise ValueError("Piper joint positions must all be finite")
    for index, (position, limits) in enumerate(
        zip(positions, PIPER_JOINT_LIMITS_DEGREES, strict=True),
        start=1,
    ):
        if position < limits[0] or position > limits[1]:
            raise ValueError(
                f"Joint {index} position {position:.6f} degrees is outside [{limits[0]:.1f}, {limits[1]:.1f}]"
            )
    return np.deg2rad(positions)


def _forward_kinematics(
    joint_radians: FloatArray,
) -> tuple[list[FloatArray], list[FloatArray], list[FloatArray]]:
    parent_transform = np.eye(4, dtype=np.float64)
    link_transforms: list[FloatArray] = []
    joint_origins: list[FloatArray] = []
    joint_axes: list[FloatArray] = []

    for joint, joint_angle in zip(_JOINT_SPECS, joint_radians, strict=True):
        joint_transform = parent_transform @ _origin_transform(
            joint.origin_xyz_m,
            joint.origin_rpy_rad,
        )
        joint_origins.append(joint_transform[:3, 3].copy())
        joint_axes.append(joint_transform[:3, :3] @ np.asarray(joint.axis, dtype=np.float64))
        child_transform = joint_transform @ _axis_angle_transform(joint.axis, float(joint_angle))
        link_transforms.append(child_transform)
        parent_transform = child_transform

    return link_transforms, joint_origins, joint_axes


def _accumulate_body_gravity(
    generalized_force: FloatArray,
    joint_origins: Sequence[FloatArray],
    joint_axes: Sequence[FloatArray],
    *,
    ancestor_count: int,
    center_world: FloatArray,
    mass_kg: float,
    gravity_force_per_kg: FloatArray,
) -> None:
    gravity_force = mass_kg * gravity_force_per_kg
    for joint_index in range(ancestor_count):
        lever_arm = center_world - joint_origins[joint_index]
        moment = np.cross(lever_arm, gravity_force)
        generalized_force[joint_index] += float(np.dot(joint_axes[joint_index], moment))


def _origin_transform(
    xyz_m: tuple[float, float, float],
    rpy_rad: tuple[float, float, float],
) -> FloatArray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _rotation_from_rpy(*rpy_rad)
    transform[:3, 3] = np.asarray(xyz_m, dtype=np.float64)
    return transform


def _rotation_from_rpy(roll: float, pitch: float, yaw: float) -> FloatArray:
    cos_roll = math.cos(roll)
    sin_roll = math.sin(roll)
    cos_pitch = math.cos(pitch)
    sin_pitch = math.sin(pitch)
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    rotation_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, cos_roll, -sin_roll], [0.0, sin_roll, cos_roll]],
        dtype=np.float64,
    )
    rotation_y = np.array(
        [[cos_pitch, 0.0, sin_pitch], [0.0, 1.0, 0.0], [-sin_pitch, 0.0, cos_pitch]],
        dtype=np.float64,
    )
    rotation_z = np.array(
        [[cos_yaw, -sin_yaw, 0.0], [sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return rotation_z @ rotation_y @ rotation_x


def _axis_angle_transform(
    axis: tuple[float, float, float],
    angle_rad: float,
) -> FloatArray:
    axis_array = np.asarray(axis, dtype=np.float64)
    axis_array /= np.linalg.norm(axis_array)
    x_value, y_value, z_value = axis_array
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)
    one_minus_cosine = 1.0 - cosine
    rotation = np.array(
        [
            [
                cosine + x_value * x_value * one_minus_cosine,
                x_value * y_value * one_minus_cosine - z_value * sine,
                x_value * z_value * one_minus_cosine + y_value * sine,
            ],
            [
                y_value * x_value * one_minus_cosine + z_value * sine,
                cosine + y_value * y_value * one_minus_cosine,
                y_value * z_value * one_minus_cosine - x_value * sine,
            ],
            [
                z_value * x_value * one_minus_cosine - y_value * sine,
                z_value * y_value * one_minus_cosine + x_value * sine,
                cosine + z_value * z_value * one_minus_cosine,
            ],
        ],
        dtype=np.float64,
    )
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    return transform


def _transform_point(
    transform: FloatArray,
    point: tuple[float, float, float],
) -> FloatArray:
    return transform[:3, :3] @ np.asarray(point, dtype=np.float64) + transform[:3, 3]
