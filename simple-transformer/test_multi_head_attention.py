import importlib

import torch
import torch.nn as nn

import model

BATCH, SEQ_LEN, D_MODEL, NUM_HEADS = 2, 5, 16, 4


def make_attention():
    torch.manual_seed(0)
    return model.MultiHeadAttention(NUM_HEADS, D_MODEL, dropout=0.0)


def test_importing_the_model_does_not_reset_the_random_seed():
    torch.manual_seed(0)
    expected = torch.rand(3)

    torch.manual_seed(0)
    importlib.reload(model)
    assert torch.equal(torch.rand(3), expected)


def test_attention_equals_softmax_of_scaled_scores_times_values():
    torch.manual_seed(0)
    d_k = 4
    q, k, v = torch.randn(3, d_k), torch.randn(5, d_k), torch.randn(5, d_k)

    out, weights = model.MultiHeadAttention.scaled_dot_product_attention(q, k, v)

    for i in range(3):
        scores = torch.stack([q[i].dot(k[j]) / d_k**0.5 for j in range(5)])
        expected_weights = scores.exp() / scores.exp().sum()
        expected_out = sum(expected_weights[j] * v[j] for j in range(5))
        assert torch.allclose(weights[i], expected_weights)
        assert torch.allclose(out[i], expected_out, atol=1e-6)


def test_matches_pytorch_multi_head_attention_with_the_same_weights():
    mha = make_attention()
    reference = nn.MultiheadAttention(D_MODEL, NUM_HEADS, bias=False, batch_first=True)
    with torch.no_grad():
        reference.in_proj_weight.copy_(
            torch.cat([mha.W_q.weight, mha.W_k.weight, mha.W_v.weight])
        )
        reference.out_proj.weight.copy_(mha.W_o.weight)

    decoder_x = torch.randn(BATCH, 3, D_MODEL)
    encoder_x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    input_ids = torch.tensor([[7, 8, 9, 0, 0], [7, 8, 9, 10, 11]])

    out, weights = mha(
        decoder_x, encoder_x, encoder_x, mask=model.create_padding_mask(input_ids)
    )
    # inverting the mask, since PyTorch marks the padding tokens with True
    expected_out, expected_weights = reference(
        decoder_x,
        encoder_x,
        encoder_x,
        key_padding_mask=input_ids == 0,
        average_attn_weights=False,
    )

    assert torch.allclose(out, expected_out, atol=1e-6)
    assert torch.allclose(weights, expected_weights, atol=1e-6)


def test_padding_mask_is_one_for_real_tokens_and_zero_for_padding():
    input_ids = torch.tensor([[7, 8, 0], [7, 8, 9]])
    mask = model.create_padding_mask(input_ids)

    assert mask.shape == (2, 1, 1, 3)
    assert mask.squeeze().tolist() == [[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]]


def test_padding_tokens_do_not_change_the_outputs_at_real_positions():
    mha = make_attention()
    mask = model.create_padding_mask(torch.tensor([[7, 8, 9, 0, 0]]))
    x = torch.randn(1, SEQ_LEN, D_MODEL)
    changed = x.clone()
    changed[:, 3:] = 100.0

    out, weights = mha(x, mask=mask)
    changed_out, _ = mha(changed, mask=mask)

    assert torch.allclose(out[:, :3], changed_out[:, :3])
    assert (weights[..., 3:] == 0).all()


def test_changing_a_later_token_does_not_change_earlier_outputs_with_a_causal_mask():
    mha = make_attention()
    causal_mask = torch.tril(torch.ones(SEQ_LEN, SEQ_LEN))
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    changed = x.clone()
    changed[:, 3] += 1.0

    out, _ = mha(x, mask=causal_mask)
    changed_out, _ = mha(changed, mask=causal_mask)

    assert torch.allclose(out[:, :3], changed_out[:, :3])
    assert not torch.allclose(out[:, 3:], changed_out[:, 3:])


def test_leaving_out_key_and_value_gives_self_attention():
    mha = make_attention()
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)

    assert torch.equal(mha(x)[0], mha(x, x, x)[0])


def test_cross_attention_takes_its_length_from_the_query():
    mha = make_attention()
    decoder_x = torch.randn(BATCH, 3, D_MODEL)
    encoder_x = torch.randn(BATCH, SEQ_LEN, D_MODEL)

    out, weights = mha(decoder_x, encoder_x, encoder_x)

    assert out.shape == (BATCH, 3, D_MODEL)
    assert weights.shape == (BATCH, NUM_HEADS, 3, SEQ_LEN)
