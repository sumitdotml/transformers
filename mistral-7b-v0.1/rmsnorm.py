import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    Divides each token vector by its root mean square, then scales it by learned weights.

    From https://arxiv.org/pdf/1910.07467, page 3.

    Args:
        d_model (int): Dimension of the token vectors.
        eps (float): Added to the mean square, so that an all-zero vector is not divided by 0.
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))  # also called scale

    def _rms(self, x: torch.Tensor) -> torch.Tensor:
        root_mean_square = torch.sqrt(
            torch.sum(x**2, dim=-1, keepdim=True) / x.shape[-1] + self.eps
        )
        return root_mean_square

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalizes x over its last dimension.

        Args:
            x (torch.Tensor): Input tensor [..., d_model]

        Returns:
            torch.Tensor: Normalized tensor, same shape as x.
        """
        rms_norm = (x / self._rms(x)) * self.gamma
        return rms_norm
