# Understanding Rotary Positional Embedding (RoPE) Implementation

## Introduction

A Transformer needs some information about token positions, because attention on its own does not see the order of the tokens. The original Transformer added sinusoidal positional embeddings to the token embeddings. Newer models like Llama 2 use Rotary Positional Embedding (RoPE).

RoPE does not add anything to the token embeddings. It rotates parts of the Query (Q) and Key (K) vectors based on their absolute position before the attention calculation. The dot product between a Query (Q) rotated by position m and a Key (K) rotated by position n then depends only on their original content and their relative position (m-n). This is how self-attention gets to know how far apart two tokens are. It does not mean that the model works well on texts longer than the ones it was trained on. That usually needs extra changes to RoPE.

In this note, I go through the RoPE module in my [model.py](./model.py) file, part by part. All the code snippets below are from that file, with shorter docstrings and comments.

---

## Overall Class Structure: `RoPE(nn.Module)`

```python
import torch
import torch.nn as nn
from typing import Tuple

class RoPE(nn.Module):
    # ... (methods defined below) ...
```

The core logic sits in a class `RoPE` that inherits from `torch.nn.Module`, so I can use it inside a larger model like any other PyTorch module. It keeps the precomputed cos and sin values, and its `forward` method does the rotation.

#

## Initialization (`__init__`)

```python
    def __init__(
        self,
        d_model: int,
        max_seq_len: int,
        base: float,
    ):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"Embedding dimension {d_model} must be even for RoPE.")
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.base = base
        # d represents half the embedding dimension, as RoPE operates on pairs.
        self.d = d_model // 2

        # starting on the CPU, since forward moves both to the device of its input
        self.cos_cached, self.sin_cached = self.RoPEFrequencyCache(
            self.d_model, self.max_seq_len, self.base, device=torch.device("cpu")
        )
```

The constructor `__init__` stores the parameters and precomputes the cos and sin values.

- `super().__init__()`: Standard PyTorch practice to initialize the parent nn.Module.
- Parameter Validation: It checks if `d_model` (the dimension RoPE operates on, typically the `head_dim` of Q and K vectors) is even. It has to be, because RoPE works by pairing up dimensions ((0, 1), (2, 3), etc.).
- Storing Parameters: It stores `d_model`, `max_seq_len`, and `base` as instance attributes for later use.
- `self.d = d_model // 2`: Calculates half the dimension, which corresponds to the number of pairs and the size of the frequency vectors needed for each position.
- Precomputation: It calls the static method `RoPEFrequencyCache`. This method calculates the cosine and sine values needed for rotation for all positions up to `max_seq_len` and all dimension pairs.
- Caching: The results (`cos_cached`, `sin_cached`) are stored as instance attributes. They start on the CPU (`device=torch.device("cpu")`). If the input is on a GPU, the first forward pass moves them there.

#

## Precomputing Frequencies (`RoPEFrequencyCache`)

```python
    @staticmethod
    def RoPEFrequencyCache(
        d_model: int, max_seq_len: int, base: float, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """ Precomputes the cosine and sine frequencies for RoPE. ... """
        d = d_model // 2
        # theta_j = 1.0 / (base ** (2j / d_model)) for j = 0..d-1
        indices_j = torch.arange(
            0, d, dtype=torch.float32, device=device
        )  # Shape: (d,)
        theta = 1.0 / (base ** ((2 * indices_j) / d_model))  # Shape: (d,)

        # positions m = 0..max_seq_len-1
        position_indices_m = torch.arange(
            max_seq_len, dtype=torch.float32, device=device
        )  # Shape: (max_seq_len,)

        # one angle m * theta_j per position and pair, (max_seq_len, 1) * (1, d) -> (max_seq_len, d)
        angles = position_indices_m[:, None] * theta[None, :]  # Shape: (max_seq_len, d)

        cos_cached = torch.cos(angles)  # Shape: (max_seq_len, d)
        sin_cached = torch.sin(angles)  # Shape: (max_seq_len, d)

        return cos_cached, sin_cached
```

This static method calculates the cos and sin values from the RoPE formula. It's static because the calculation depends only on the arguments and uses nothing stored on the instance.

- `d = d_model // 2`: Again, get the half-dimension.
- `indices_j`: Creates a tensor representing the pair indices `j` from 0 to `d-1`. Shape [d].
- `theta`: Calculates the base frequencies `θ_j` for each pair `j` using the formula `θ_j = 1 / (base^(2j / d_model))`. This results in higher frequencies (larger `θ`) for earlier pairs (smaller `j`) and lower frequencies for later pairs. Shape [d].
- `position_indices_m`: Creates a tensor representing the absolute positions `m` from 0 to `max_seq_len - 1`. Shape [max_seq_len].
- `angles`: One rotation angle for every position and every pair.
  - `position_indices_m[:, None]` reshapes `m` to [max_seq_len, 1].
  - `theta[None, :]` reshapes `theta` to [1, d].
  - Broadcasting the multiplication `*` computes `m * θ_j` for all combinations, resulting in a tensor of shape [max_seq_len, d]. Each element `angles[m, j]` holds the rotation angle for position `m` and pair `j`.
- `cos_cached`, `sin_cached`: Applies `torch.cos` and `torch.sin` element-wise to the `angles` tensor. These are the values the rotation needs later. Shape `[max_seq_len, d]` each.
- Return: Returns the precomputed cosine and sine tables.

#

## Applying the Rotation (`apply_rope`)

```python
    @staticmethod
    def apply_rope(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """ Rotates each pair (2j, 2j+1) of the last dimension by the angle of its position. ... """
        # adding size-1 dims, so that every batch item and head gets the same rotation
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
        for _ in range(x.ndim - 3):
            cos = cos.unsqueeze(-2)
            sin = sin.unsqueeze(-2)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        x_rotated_even = x_even * cos - x_odd * sin
        x_rotated_odd = x_even * sin + x_odd * cos

        # interleaving (i.e., merging) the dimensions again
        x_rotated = torch.empty_like(x)
        x_rotated[..., 0::2] = x_rotated_even
        x_rotated[..., 1::2] = x_rotated_odd

        return x_rotated
```

This static method applies the rotation to an input tensor x (which could be Q or K) using the precomputed cos and sin values for the relevant positions.

(1) Broadcasting

- The input `cos` and `sin` have shape `[seq_len, d]`. The input `x` might have more dimensions, like `[batch, seq_len, heads, d_model]` or `[batch, seq_len, d_model]`.
- `cos = cos.unsqueeze(0)` adds a batch dimension `[1, seq_len, d]`.
- The loop `for _ in range(x.ndim - 3)` adds singleton dimensions for any intermediate dimensions (like the heads dimension). For x with shape `[b, s, h, d_model]`, `cos` becomes `[1, s, 1, d]`. This ensures that `cos` and `sin` align correctly with `x` along the sequence (s) and feature (d) dimensions, while broadcasting over batch (b) and heads (h).

(2) Rotation

- `x_even = x[..., 0::2]`: Selects all even-indexed features along the last dimension (dim 0, 2, 4...). Shape [..., d].
- `x_odd = x[..., 1::2]`: Selects all odd-indexed features (dim 1, 3, 5...). Shape [..., d].
- `x_rotated_even = x_even * cos - x_odd * sin`: Implements the first part of the 2D rotation formula (x' = x*cosθ - y*sinθ). Note that `cos` and `sin` (shape [..., d]) broadcast correctly against `x_even/x_odd` (shape [..., d]).
- `x_rotated_odd = x_even * sin + x_odd * cos`: Implements the second part (y' = x*sinθ + y*cosθ).
- `x_rotated = torch.empty_like(x)`: Creates an empty tensor with the same shape as the original input `x`.
- `x_rotated[..., 0::2] = x_rotated_even`: Places the rotated even parts back into the even slots.
- `x_rotated[..., 1::2] = x_rotated_odd`: Places the rotated odd parts back into the odd slots, completing the rotated tensor.

It returns the tensor `x_rotated` with the same shape as `x`. The position of each token is now in the direction of its vector.

> Note: Other codebases often use a function called `rotate_half` for this. It pairs dimension `j` with dimension `j + d` instead of pairing neighbors like I do here. Both work, but weights trained with one layout have to be reordered for the other.

#

## The Forward Pass (forward)

```python
    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """ Forward pass applying RoPE across the sequence dimension. ... """
        seq_len = x.shape[1]

        if not (0 <= offset and offset + seq_len <= self.max_seq_len):
            raise ValueError(
                f"Request absolute positions [{offset}:{offset + seq_len}] (i.e., "
                f"sequence length {seq_len}) + offset {offset} are out of bounds for "
                f"max_seq_len {self.max_seq_len}"
            )

        if self.cos_cached.device != x.device:
            self.cos_cached = self.cos_cached.to(x.device)
            self.sin_cached = self.sin_cached.to(x.device)

        cos_values = self.cos_cached[offset : offset + seq_len]
        sin_values = self.sin_cached[offset : offset + seq_len]

        return self.apply_rope(x, cos_values, sin_values)
```

This is the method that runs when we use the RoPE module (e.g., `rotated_q = rope_module(q, offset=...)`). It picks the right rows of the cos and sin tables and rotates x with them.

- Input Arguments:

  - `x`: The input tensor (e.g., Q or K after projection and reshaping for multi-head attention). Expected shape like [batch, seq_len, ..., d_model].
  - `offset`: The absolute position of the first token of x in the whole sequence. It defaults to 0.
- `seq_len = x.shape[1]`: Determines the length of the current input sequence from the tensor shape.
- Bounds Check: Validates that the requested absolute positions (`offset` to `offset + seq_len - 1`) are within the range for which frequencies were precomputed (`max_seq_len`). Longer sequences or invalid offsets raise a `ValueError` that names the positions.
- Device Synchronization: Checks if the cached cos and sin tensors are on the same device as the input x. If not (e.g., first forward pass on a GPU), it moves the cache to the correct device. This only happens once per device change.
- Slicing the Cache: The offset decides which rows are used.
  - `cos_values = self.cos_cached[offset : offset + seq_len]` selects the rows from the precomputed cosine table corresponding to the absolute positions of the tokens in the input sequence x.
  - Similarly for `sin_values`.
  - If offset=0 (training/prompt), it gets values for positions 0 to seq_len-1.
  - If offset=t and seq_len=1 (generation), it gets the single row for position t.
  - The resulting `cos_values` and `sin_values` have shape [seq_len, d].
- Applying Rotation: Calls the `apply_rope` static method, passing the input tensor x and the `cos_values` and `sin_values` of its positions.
- Return: Returns the tensor x with RoPE applied.

#

## How it Fits Together & Usage

The attention module creates one instance of RoPE in its `__init__`, with the head dimension, max sequence length, and base.

In the forward pass, attention does the following:

- Calculate the Q and K tensors.
- Split them into heads ([batch, seq_len, heads, head_dim]), but do not transpose yet. RoPE reads dim 1 as the position axis, and after the transpose dim 1 would be the heads.
- Determine the correct offset. For training or processing a whole prompt, offset = 0. For generation at step t using KV caching, offset = t (the length of the cache before adding the current token).
- Apply the RoPE module:

```python
# Assuming self.rope = RoPE(head_dim, max_seq_len, base)
# q, k have shape [b, s, h, d], so dim 1 is the position axis
# kv_cache_len is the length of sequence already processed (0 for prompt)
q_rotated = self.rope(q, offset=kv_cache_len)
k_rotated = self.rope(k, offset=kv_cache_len)
# Now move the heads in front for the attention calculation: [b, s, h, d] -> [b, h, s, d]
q_rotated = q_rotated.transpose(1, 2)
k_rotated = k_rotated.transpose(1, 2)
```

#

## Summary

In short, my RoPE module does these things:

- It precomputes the cos and sin values for every position and pair once, so the forward pass only looks them up.
- Its forward method takes an offset, so the same code works for full sequences (training/prompt) and for one new token at a time (inference with KV caching).
- The math sits in two static methods (`RoPEFrequencyCache`, `apply_rope`).
- It moves the cached values to the device of the input, and raises an error for positions that are out of range.

---