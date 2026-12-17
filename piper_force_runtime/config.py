"""Force configuration frozen with the V3 feature frontend, without Torch/JAX."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ForceFeaturesConfig:
    torque_per_amp_nm_per_a: tuple[float, ...] = (1.18125, 1.18125, 1.18125, 0.95844, 0.95844, 0.95844)
    length_scale_m: float = 0.1
    condition_limit: float = 100.0
    min_normalized_singular_value: float = 0.001
