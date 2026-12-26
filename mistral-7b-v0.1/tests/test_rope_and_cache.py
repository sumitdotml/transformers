import torch
from attention import GroupedQueryAttention

SLIDING_WINDOW = 4


@torch.no_grad()
def test_attention_depends_on_token_order():
    """Swapping two earlier tokens changes what the last token reads from them."""
    torch.manual_seed(0)
    attention = GroupedQueryAttention(
        d_model=32,
        num_heads=4,
        num_kv_heads=2,
        rope_base=10000.0,
        sliding_window=SLIDING_WINDOW,
        max_position_embeddings=16,
    )
    x = torch.randn(1, 4, 32)  # [batch, seq_len, d_model]
    swapped = x[:, [1, 0, 2, 3]]

    output, _ = attention(x)
    output_swapped, _ = attention(swapped)

    assert not torch.allclose(output[:, -1], output_swapped[:, -1], atol=1e-4)
