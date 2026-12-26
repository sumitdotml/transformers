import torch
from model import GroupedMultiQueryAttention, Llama2, RoPE


def tiny_llama():
    torch.manual_seed(0)
    return Llama2(
        vocab_size=32,
        hidden_dim=32,
        num_decoder_layers=2,
        num_heads=4,
        num_kv_heads=2,
        ffn_dim=64,
        max_seq_len=16,
        rope_base=10000.0,
        norm_eps=1e-5,
    ).eval()


def test_rope_rotates_by_position_and_not_by_head():
    """The same vector is rotated differently at each position, but equally in each head."""
    rope = RoPE(d_model=8, max_seq_len=16, base=10000.0)
    rotated = rope(torch.ones(1, 5, 4, 8))  # [batch, seq_len, num_heads, head_dim]

    for position in range(1, 5):
        assert not torch.allclose(rotated[:, position], rotated[:, 0])
    for head in range(1, 4):
        assert torch.equal(rotated[:, :, head], rotated[:, :, 0])


def test_rope_dot_product_depends_only_on_distance():
    """A query at position m and a key at position n score the same for equal m - n."""
    torch.manual_seed(0)
    rope = RoPE(d_model=8, max_seq_len=16, base=10000.0)
    q, k = torch.randn(2, 1, 1, 1, 8)  # each [batch, seq_len, num_heads, head_dim]

    def score(m, n):
        return (rope(q, offset=m) * rope(k, offset=n)).sum()

    assert torch.allclose(score(5, 3), score(12, 10), atol=1e-5)
    assert not torch.allclose(score(5, 3), score(5, 1), atol=1e-2)


def test_attention_depends_on_token_order():
    """Swapping two earlier tokens changes what the last token reads from them."""
    torch.manual_seed(0)
    attention = GroupedMultiQueryAttention(
        hidden_dim=32, num_heads=4, num_kv_heads=2, max_seq_len=16, rope_base=10000.0
    )
    x = torch.randn(1, 5, 32)  # [batch, seq_len, hidden_dim]
    swapped = x[:, [1, 0, 2, 3, 4]]

    output, _ = attention(x)
    output_swapped, _ = attention(swapped)

    assert not torch.allclose(output[:, -1], output_swapped[:, -1], atol=1e-4)


def test_later_tokens_do_not_change_earlier_logits():
    """Changing only the last token leaves the logits at all earlier positions alone."""
    model = tiny_llama()
    logits, _ = model(torch.tensor([[1, 2, 3, 4, 5]]))
    logits_changed, _ = model(torch.tensor([[1, 2, 3, 4, 9]]))

    assert torch.allclose(logits[:, :-1], logits_changed[:, :-1], atol=1e-5)
    assert not torch.allclose(logits[:, -1], logits_changed[:, -1], atol=1e-2)


def test_cached_pass_matches_full_pass():
    """Feeding tokens one by one through the KV cache gives the full-pass logits."""
    model = tiny_llama()
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    full_logits, _ = model(input_ids)

    cache = None
    for position in range(input_ids.shape[1]):
        logits, cache = model(
            input_ids[:, position : position + 1],
            offset=position,
            past_key_values=cache,
        )
        assert torch.allclose(logits[:, 0], full_logits[:, position], atol=1e-5)


def test_cached_chunk_matches_full_pass():
    """A chunk of several tokens after a cached prompt also gives the full-pass logits."""
    model = tiny_llama()
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    full_logits, _ = model(input_ids)

    _, cache = model(input_ids[:, :3])
    logits, _ = model(input_ids[:, 3:], offset=3, past_key_values=cache)

    assert torch.allclose(logits, full_logits[:, 3:], atol=1e-5)


def test_output_head_has_its_own_weights():
    """LLaMA2 does not share weights between the embedding and the output head."""
    model = tiny_llama()

    assert model.lm_head.weight is not model.embedding.weight
