import torch
from torch import nn


class StateAttentionEncoder(nn.Module):
    """Encode ego state with a stable baseline and Pluto-style attention residual.

    The first ``state_channels - 1`` values are the original DiffusionDrive ego
    state, while the last value is the estimated steering angle. Keeping the
    original linear path prevents state dropout from removing all motion cues.
    Steering and token attention are learned through zero-initialized gates, so
    the module starts from the original encoder behavior. Auxiliary modules are
    initialized in a forked RNG context to preserve baseline reproducibility.
    """

    def __init__(
        self,
        state_channels: int,
        hidden_dim: int,
        state_dropout: float = 0.75,
        always_visible_channels: int = 4,
        num_heads: int = 4,
        attention_gate_init: float = 0.0,
        steering_max_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if state_channels < 2:
            raise ValueError("state_channels must include baseline state and steering")
        if not 0.0 <= state_dropout <= 1.0:
            raise ValueError(f"state_dropout must be in [0, 1], got {state_dropout}")
        if not 0 <= always_visible_channels <= state_channels:
            raise ValueError(
                "always_visible_channels must be between 0 and state_channels"
            )
        if steering_max_scale < 0:
            raise ValueError("steering_max_scale must be non-negative")

        self.state_channels = state_channels
        self.baseline_channels = state_channels - 1
        self.state_dropout = state_dropout
        self.always_visible_channels = always_visible_channels
        self.steering_max_scale = steering_max_scale

        # Preserve the original DiffusionDrive status encoder as the main path.
        self.baseline_encoder = nn.Linear(self.baseline_channels, hidden_dim)

        # Do not let auxiliary parameter initialization shift the RNG sequence
        # used by the rest of DiffusionDrive. With the same global seed, every
        # baseline parameter after this module remains reproducible.
        with torch.random.fork_rng(devices=[]):
            self.steering_encoder = nn.Linear(1, hidden_dim, bias=False)
            self.channel_embeddings = nn.ModuleList(
                nn.Linear(1, hidden_dim) for _ in range(state_channels)
            )
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
            )
            self.position_embedding = nn.Parameter(
                torch.empty(1, state_channels, hidden_dim)
            )
            self.query = nn.Parameter(torch.empty(1, 1, hidden_dim))

            nn.init.normal_(self.position_embedding, std=0.02)
            nn.init.normal_(self.query, std=0.02)

        self.steering_gate = nn.Parameter(torch.tensor(0.0))
        self.attention_gate = nn.Parameter(torch.tensor(float(attention_gate_init)))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if state.shape[-1] != self.state_channels:
            raise ValueError(
                f"Expected {self.state_channels} ego-state channels, "
                f"but received {state.shape[-1]}. Rebuild the feature cache."
            )

        state_tokens = torch.stack(
            [
                embedding(state[:, channel_idx, None])
                for channel_idx, embedding in enumerate(self.channel_embeddings)
            ],
            dim=1,
        )
        state_tokens = state_tokens + self.position_embedding

        key_padding_mask = None
        num_dropout_channels = self.state_channels - self.always_visible_channels
        if self.training and self.state_dropout > 0 and num_dropout_channels > 0:
            key_padding_mask = torch.zeros(
                state.shape[0], self.state_channels, dtype=torch.bool, device=state.device
            )
            key_padding_mask[:, self.always_visible_channels :] = (
                torch.rand(state.shape[0], num_dropout_channels, device=state.device)
                < self.state_dropout
            )

        query = self.query.expand(state.shape[0], -1, -1)
        attention_encoding = self.attention(
            query=query,
            key=state_tokens,
            value=state_tokens,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0][:, 0]

        baseline_encoding = self.baseline_encoder(state[:, : self.baseline_channels])
        steering_encoding = self.steering_encoder(state[:, -1:])
        steering_scale = self.steering_max_scale * torch.tanh(self.steering_gate)
        attention_scale = torch.tanh(self.attention_gate)
        return (
            baseline_encoding
            + steering_scale * steering_encoding
            + attention_scale * attention_encoding
        )
