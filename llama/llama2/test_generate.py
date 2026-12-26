from types import SimpleNamespace

import torch
from generate import generate_text

EOS = 2


class FakeTokenizer:
    """Turns "5 6" into the tokens 5 and 6, and the other way round."""

    eos_token_id = EOS

    def __call__(self, prompt, return_tensors):
        return SimpleNamespace(
            input_ids=torch.tensor([[int(token) for token in prompt.split()]])
        )

    def decode(self, token_ids, skip_special_tokens):
        return " ".join(str(token) for token in token_ids if token != EOS)


class FakeModel:
    """Always predicts the next token of `answer`, and records what it was fed."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def __call__(self, input_ids, offset=0, past_key_values=None):
        logits = torch.full((1, input_ids.shape[1], 10), -1e9)
        logits[0, -1, self.answer[len(self.calls)]] = 0.0
        self.calls.append((input_ids.tolist()[0], offset))
        return logits, "cache"


def test_each_new_token_is_fed_once_at_the_next_position():
    """After the prompt, the model gets one new token at a time with the right offset."""
    model = FakeModel(answer=[7, 8, 9])
    generate_text(model, FakeTokenizer(), "5 6", max_new_tokens=3)

    assert model.calls == [([5, 6], 0), ([7], 2), ([8], 3)]


def test_generation_stops_when_the_first_new_token_is_eos():
    """An end token right after the prompt also ends the text."""
    model = FakeModel(answer=[EOS, 7, 8])
    generate_text(model, FakeTokenizer(), "5 6", max_new_tokens=3)

    assert len(model.calls) == 1


def test_space_between_prompt_and_answer_is_kept():
    """The answer is decoded together with the prompt, so the space between them survives."""
    model = FakeModel(answer=[7, 8, EOS])
    text = generate_text(model, FakeTokenizer(), "5 6", max_new_tokens=3)

    assert text == "5 6 7 8"
