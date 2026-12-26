import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    """
    SwiGLU feed-forward network.

    One projection goes through SiLU (Swish) and becomes a gate for the other one. A third
    projection brings the result back to hidden_dim.

    Args:
        hidden_dim (int): Input and output dimension.
        ffn_dim (int): Inner dimension.
    """

    def __init__(self, hidden_dim: int, ffn_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim

        self.w_gate = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.w_up = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies the feed-forward network to each token separately.

        Args:
            x (torch.Tensor): Input tensor [batch_size, seq_len, hidden_dim]

        Returns:
            torch.Tensor: Output tensor [batch_size, seq_len, hidden_dim]
        """
        gate = self.w_gate(x)  # [batch_size, seq_len, ffn_dim]
        up = self.w_up(x)  # [batch_size, seq_len, ffn_dim]

        activated_gate = F.silu(gate)  # [batch_size, seq_len, ffn_dim]

        intermediate = activated_gate * up  # [batch_size, seq_len, ffn_dim]

        output = self.w_down(intermediate)  # [batch_size, seq_len, hidden_dim]

        return output
