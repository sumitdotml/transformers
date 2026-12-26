import pytest
import torch
from attention import GroupedQueryAttention
from mistral import Mistral

SLIDING_WINDOW = 4


def tiny_mistral():
    torch.manual_seed(0)
    return Mistral(
        vocab_size=32,
        hidden_dim=32,
        max_positional_embeddings=16,
        eps=1e-5,
        rope_base=10000.0,
        sliding_window=SLIDING_WINDOW,
        ffn_dim=64,
        num_blocks=2,
        num_heads=4,
        num_kv_heads=2,
    ).eval()


def run_in_chunks(model, input_ids, chunk_len):
    """Feeds the tokens chunk by chunk through the KV cache and joins the logits."""
    all_logits, cache = [], None
    for offset in range(0, input_ids.shape[1], chunk_len):
        chunk = input_ids[:, offset : offset + chunk_len]
        logits, cache = model(chunk, offset=offset, past_key_values=cache)
        all_logits.append(logits)
    return torch.cat(all_logits, dim=1)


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


@torch.no_grad()
def test_cached_pass_matches_full_pass():
    """Feeding tokens one by one through the KV cache gives the full-pass logits."""
    model = tiny_mistral()
    input_ids = torch.tensor([[1, 2, 3, 4]])  # fits in the window
    full_logits, _ = model(input_ids)

    assert torch.allclose(run_in_chunks(model, input_ids, 1), full_logits, atol=1e-5)


@torch.no_grad()
@pytest.mark.parametrize("chunk_len", [1, 3, 5])
def test_prompt_longer_than_window_matches_cached_pass(chunk_len):
    """A prompt longer than the window gives the same logits whole or in chunks."""
    model = tiny_mistral()
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    full_logits, _ = model(input_ids)

    assert not full_logits.isnan().any()
    chunked_logits = run_in_chunks(model, input_ids, chunk_len)
    assert torch.allclose(chunked_logits, full_logits, atol=1e-5)


@torch.no_grad()
def test_token_outside_window_has_no_effect():
    """With one block, the last token cannot see a token that left the window."""
    model = tiny_mistral()
    model.blocks = model.blocks[:1]
    logits, _ = model(torch.tensor([[1, 2, 3, 4, 5, 6]]))
    logits_changed, _ = model(torch.tensor([[1, 9, 3, 4, 5, 6]]))

    assert torch.allclose(logits[:, -1], logits_changed[:, -1], atol=1e-5)
    assert not torch.allclose(logits[:, -2], logits_changed[:, -2], atol=1e-2)


@torch.no_grad()
def test_resumed_chat_uses_the_cache_it_is_given():
    """Chat A continues correctly from its saved cache after chat B ran in between."""
    model = tiny_mistral()
    chat_a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    chat_b = torch.tensor([[9, 8, 7, 6, 5]])
    full_logits, _ = model(chat_a)

    _, cache_a = model(chat_a[:, :5])
    model(chat_b)
    logits, _ = model(chat_a[:, 5:], offset=5, past_key_values=cache_a)

    assert torch.allclose(logits, full_logits[:, 5:], atol=1e-5)


@torch.no_grad()
def test_one_saved_cache_can_be_continued_twice():
    """Continuing a saved prompt once leaves the saved cache as it was."""
    model = tiny_mistral()
    _, prompt_cache = model(torch.tensor([[1, 2, 3, 4, 5]]))
    answer = torch.tensor([[6, 7, 8]])

    first, _ = model(answer, offset=5, past_key_values=prompt_cache)
    second, _ = model(answer, offset=5, past_key_values=prompt_cache)

    assert torch.equal(first, second)


def test_second_training_step_does_not_reach_into_the_first():
    """A new text starts with an empty cache, so its gradients stop at its own tokens."""
    model = tiny_mistral()
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])

    for _ in range(2):
        logits, _ = model(input_ids)
        logits.sum().backward()


@torch.no_grad()
def test_mask_for_only_the_new_token_lines_up_with_that_token():
    """A mask that hides nothing changes nothing, even if it leaves out the cached tokens."""
    model = tiny_mistral()
    _, cache = model(torch.tensor([[1, 2, 3, 4, 5]]))
    new_token = torch.tensor([[6]])
    mask = torch.zeros(1, 1, 1, 1)  # [batch, 1, 1, seq_len]

    logits, _ = model(new_token, offset=5, past_key_values=cache)
    logits_masked, _ = model(
        new_token, offset=5, past_key_values=cache, padding_mask=mask
    )

    assert torch.equal(logits, logits_masked)


@torch.no_grad()
@pytest.mark.parametrize("num_left, num_right", [(2, 0), (0, 5)])
def test_padding_does_not_change_the_real_tokens(num_left, num_right):
    """Real tokens get the logits they get without padding, on whichever side the padding is."""
    model = tiny_mistral()
    real = torch.tensor([[1, 2, 3, 4, 5]])
    expected_logits, _ = model(real)

    padded = torch.nn.functional.pad(real, (num_left, num_right), value=0)
    is_real = torch.zeros(padded.shape[1], dtype=torch.bool)
    is_real[num_left : num_left + real.shape[1]] = True
    mask = torch.zeros(1, 1, 1, padded.shape[1])  # [batch, 1, 1, seq_len]
    mask[..., ~is_real] = float("-inf")

    logits, _ = model(padded, padding_mask=mask)

    assert torch.allclose(logits[:, is_real], expected_logits, atol=1e-5)
