import torch
from torch import nn


class EgoStateDropout(nn.Module):
    """Drop motion-state groups while keeping the driving command visible.

    The expected state layout is command (4), velocity (2), acceleration (2),
    and steering (1). Velocity, acceleration, and steering use independent
    group masks so vector components are never partially dropped. Dropped
    groups are zeroed without inverted-dropout scaling because these values are
    physical measurements rather than generic hidden activations.
    """

    _COMMAND_DIM = 4
    _MOTION_GROUP_DIMS = (2, 2, 1)
    _STATE_DIM = _COMMAND_DIM + sum(_MOTION_GROUP_DIMS)

    def __init__(self, probability: float) -> None:
        super().__init__()
        if not 0.0 <= probability <= 1.0:
            raise ValueError(
                f"Ego-state dropout probability must be in [0, 1], got {probability}"
            )
        self.probability = probability

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if state.shape[-1] != self._STATE_DIM:
            raise ValueError(
                f"Expected {self._STATE_DIM} ego-state channels, "
                f"but received {state.shape[-1]}"
            )
        if not self.training or self.probability == 0.0:
            return state

        mask_shape = (*state.shape[:-1], 1)
        group_masks = []
        for group_dim in self._MOTION_GROUP_DIMS:
            keep_mask = torch.rand(mask_shape, device=state.device) >= self.probability
            group_masks.append(keep_mask.expand(*state.shape[:-1], group_dim))
        motion_mask = torch.cat(group_masks, dim=-1).to(dtype=state.dtype)

        return torch.cat(
            [
                state[..., : self._COMMAND_DIM],
                state[..., self._COMMAND_DIM :] * motion_mask,
            ],
            dim=-1,
        )
