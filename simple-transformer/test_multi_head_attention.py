import importlib

import torch

import model


def test_importing_the_model_does_not_reset_the_random_seed():
    torch.manual_seed(0)
    expected = torch.rand(3)

    torch.manual_seed(0)
    importlib.reload(model)
    assert torch.equal(torch.rand(3), expected)
