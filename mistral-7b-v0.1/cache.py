from typing import Tuple

import torch
import torch.nn as nn


class RollingBufferCache(nn.Module):
    """
    Rolling buffer that keeps the keys and values of the last `buffer_size` tokens.

    The token at position p goes into slot p % buffer_size. Once the buffer is full, each new
    token overwrites the oldest one, which no later token can attend to anymore.

    Args:
        buffer_size (int): Number of tokens to keep. This is the sliding window size.
        kv_dim (int): Dimension of the key and value vectors per head (head_dim).
    """

    def __init__(
        self,
        buffer_size: int,
        kv_dim: int,
    ):
        super().__init__()
        self.buffer_size = buffer_size
        self.kv_dim = kv_dim

        # both [batch, num_kv_heads, buffer_size, head_dim] once filled. leaving them out of the
        # state_dict, because they belong to one text and not to the model
        self.register_buffer("k_cache", None, persistent=False)
        self.register_buffer("v_cache", None, persistent=False)

    def _ensure_cache_initialized(
        self,
        batch: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        """Creates empty cache tensors if there are none yet or if the batch size changed."""
        if self.k_cache is None or self.k_cache.size(0) != batch:
            self.k_cache = torch.zeros(
                (batch, num_heads, self.buffer_size, head_dim),
                dtype=dtype,
                device=device,
            )
            self.v_cache = torch.zeros(
                (batch, num_heads, self.buffer_size, head_dim),
                dtype=dtype,
                device=device,
            )

    def join_past(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        current_seq_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Puts the cached tokens that the new tokens can still attend to in front of the new ones.

        Args:
            k (torch.Tensor): New keys [batch, num_kv_heads, seq_len, head_dim]
            v (torch.Tensor): New values [batch, num_kv_heads, seq_len, head_dim]
            current_seq_len (int): Number of tokens so far, new ones included
                (offset + seq_len).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Keys and values, each
                [batch, num_kv_heads, past_len + seq_len, head_dim], where past_len is at most
                buffer_size - 1.
        """
        batch, num_heads, seq_len, head_dim = k.shape
        self._ensure_cache_initialized(
            batch, num_heads, head_dim, k.dtype, k.device)

        # taking at most buffer_size - 1 past tokens, because the first new token also sees itself
        start_pos = current_seq_len - seq_len
        past_len = min(start_pos, self.buffer_size - 1)
        past_positions = torch.arange(
            start_pos - past_len, start_pos, device=k.device)
        physical_indices = past_positions % self.buffer_size

        k_joined = torch.cat([self.k_cache[:, :, physical_indices], k], dim=2)
        v_joined = torch.cat([self.v_cache[:, :, physical_indices], v], dim=2)
        return k_joined, v_joined

    def update(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        current_seq_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Writes the new keys and values into the cache and returns what the cache now holds.

        Args:
            k (torch.Tensor): New keys [batch, num_kv_heads, seq_len, head_dim]
            v (torch.Tensor): New values [batch, num_kv_heads, seq_len, head_dim]
            current_seq_len (int): Number of tokens so far, new ones included
                (offset + seq_len).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Keys and values of the last tokens, oldest
                first, each [batch, num_kv_heads, window_size, head_dim], where window_size is
                at most buffer_size.
        """
        # keeping only the last buffer_size tokens, so that a long chunk writes each slot once
        k = k[:, :, -self.buffer_size:]
        v = v[:, :, -self.buffer_size:]
        batch, num_heads, seq_len, head_dim = k.shape

        self._ensure_cache_initialized(
            batch, num_heads, head_dim, k.dtype, k.device)

        start_idx = (current_seq_len - seq_len) % self.buffer_size

        indices = torch.arange(seq_len, device=k.device)
        cache_indices = (start_idx + indices) % self.buffer_size

        # writing into a copy, because the caller can still hold the old tensors as a saved cache
        self.k_cache = self.k_cache.index_copy(2, cache_indices, k)
        self.v_cache = self.v_cache.index_copy(2, cache_indices, v)

        # reading in the order of the token positions, since slot 0 is not always the oldest
        window_size = min(current_seq_len, self.buffer_size)
        window_positions = torch.arange(
            current_seq_len - window_size, current_seq_len, device=k.device)
        physical_indices = window_positions % self.buffer_size
        k_window = self.k_cache[:, :, physical_indices]
        v_window = self.v_cache[:, :, physical_indices]

        return k_window, v_window
