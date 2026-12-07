"""Jacobian-Guided Adaptive Recurrence (JGAR) — Open Reference Implementation.

Working concept / experimental research blueprint accompanying:
"Jacobian-Guided Adaptive Recurrence: Learning to Allocate Internal Computation
via Local Sensitivity Diagnostics" (v0.1).
"""

from .maze import generate_maze_dataset
from .tasks import (
    generate_carry_addition_dataset,
    generate_parity_dataset,
    generate_pointer_chasing_dataset,
)

__all__ = [
    "generate_parity_dataset",
    "generate_carry_addition_dataset",
    "generate_pointer_chasing_dataset",
    "generate_maze_dataset",
]

try:
    from .lm import JGARLMConfig, JGARLMOutput, JGARLanguageModel, compute_lm_loss
    from .maze import JGARGridMazeConfig, JGARGridMazeModel, JGARGridMazeOutput, compute_maze_loss
    from .model import JGARConfig, JGAROutput, JGARTransformer, compute_jgar_loss
    from .probes import (
        amortized_power_iteration_step,
        directional_contraction_jvp,
        finite_difference_jvp,
        hutchinson_frobenius_jvp,
        residual_jacobian_direct_fd,
        residual_jacobian_fd,
        residual_jacobian_jvp,
    )

    __all__ += [
        "JGARConfig",
        "JGAROutput",
        "JGARTransformer",
        "compute_jgar_loss",
        "JGARGridMazeConfig",
        "JGARGridMazeModel",
        "JGARGridMazeOutput",
        "compute_maze_loss",
        "JGARLMConfig",
        "JGARLMOutput",
        "JGARLanguageModel",
        "compute_lm_loss",
        "directional_contraction_jvp",
        "hutchinson_frobenius_jvp",
        "amortized_power_iteration_step",
        "finite_difference_jvp",
        "residual_jacobian_jvp",
        "residual_jacobian_fd",
        "residual_jacobian_direct_fd",
    ]
except ImportError:  # Allows importing pure-Python Tier 1 task generators without PyTorch
    pass
