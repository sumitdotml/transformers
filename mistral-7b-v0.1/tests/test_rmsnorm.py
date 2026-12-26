import torch
from rmsnorm import RMSNorm


def test_all_zero_input_stays_zero():
    """An all-zero vector has nothing to scale, so it comes out as zeros and not NaN."""
    normed = RMSNorm(d_model=8)(torch.zeros(1, 8))

    assert torch.equal(normed, torch.zeros(1, 8))


def test_output_has_unit_root_mean_square():
    """Each token vector is scaled so that the mean of its squares is 1."""
    torch.manual_seed(0)
    normed = RMSNorm(d_model=8)(torch.randn(2, 3, 8) * 50)  # [batch, seq_len, d_model]

    assert torch.allclose(normed.pow(2).mean(dim=-1), torch.ones(2, 3), atol=1e-5)
