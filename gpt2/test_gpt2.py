import math

import torch
from forward_trace import tokenize
from model import GPT2, config

tiny_config = config | {"embed_dim": 32, "n_head": 4, "n_layer": 2, "vocab_size": 100}


def test_changing_a_later_token_does_not_change_earlier_logits():
    model = GPT2(tiny_config).eval()
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    changed = torch.tensor([[1, 2, 3, 4, 9]])
    torch.testing.assert_close(model(tokens)[:, :4], model(changed)[:, :4])


def test_swapping_earlier_tokens_changes_the_last_logits():
    model = GPT2(tiny_config).eval()
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    swapped = torch.tensor([[2, 1, 3, 4, 5]])
    assert not torch.allclose(model(tokens)[:, -1], model(swapped)[:, -1])


def test_tokenizer_ignores_a_local_folder_named_gpt2(tmp_path, monkeypatch):
    (tmp_path / "gpt2").mkdir()
    monkeypatch.chdir(tmp_path)
    tokens = tokenize("Another day of waking up")
    assert tokens.tolist() == [[6610, 1110, 286, 23137, 510]]


def test_parameter_count_matches_released_gpt2():
    # building on the meta device, which tracks shapes without allocating the weights
    with torch.device("meta"):
        model = GPT2(config)
    assert sum(p.numel() for p in model.parameters()) == 124_439_808


def test_fresh_model_loss_is_close_to_a_uniform_guess():
    torch.manual_seed(0)
    model = GPT2(tiny_config).eval()
    tokens = torch.randint(0, 100, (8, 65))
    logits = model(tokens[:, :-1])
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), tokens[:, 1:].flatten()
    )
    assert abs(loss.item() - math.log(100)) < 0.1
