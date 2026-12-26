from typing import Optional

import torch
import torch.nn as nn


class SlidingWindowMask(nn.Module):
    """
    Builds the attention mask for Mistral, which hides 3 kinds of keys from a token.

    1. Later tokens (causal mask)
    2. Tokens that are sliding_window or more positions back
    3. Padding tokens, if a padding mask is given

    Args:
        sliding_window (int): Number of tokens each token can attend to, itself included.
    """

    def __init__(self, sliding_window: int):
        super().__init__()
        self.sliding_window = sliding_window

    def get_mask(
        self,
        batch_size: int,
        q_len: int,
        kv_len: int,
        offset: int,
        input_padding_mask: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """
        Builds the mask that gets added to the attention scores.

        Args:
            batch_size (int): Batch size of the input.
            q_len (int): Number of queries, which are the new tokens.
            kv_len (int): Number of keys, which are the cached tokens and the new tokens.
            offset (int): Position of the first query in the whole text.
            input_padding_mask (torch.Tensor, optional): 0 for real tokens and -inf for padding,
                [batch_size, 1, q_len or 1, total_len]. It ends at the newest token, and tokens
                it leaves out count as real.
            device (torch.device, optional): Device for the mask.
            dtype (torch.dtype, optional): Data type for the mask.

        Returns:
            torch.Tensor: Mask [batch_size, 1, q_len, kv_len] with 0 where a query can attend to
                a key, and -inf where it cannot.
        """
        q_positions = offset + torch.arange(q_len, device=device)
        q_positions = q_positions.unsqueeze(-1)  # [q_len, 1]

        # counting back from the newest token, because the keys always end there
        k_start = offset + q_len - kv_len
        k_positions = k_start + torch.arange(kv_len, device=device)
        k_positions = k_positions.unsqueeze(0)  # [1, kv_len]

        min_k_position = q_positions - self.sliding_window + 1  # [q_len, 1]
        mask_condition = (k_positions < min_k_position) | (
            k_positions > q_positions)
        causal_window_mask = torch.where(
            mask_condition,
            torch.tensor(float("-inf"), device=device, dtype=dtype),
            torch.tensor(0.0, device=device, dtype=dtype),
        )  # [q_len, kv_len]

        causal_window_mask = causal_window_mask.expand(
            batch_size, 1, q_len, kv_len)

        if input_padding_mask is None:
            return causal_window_mask

        # lining up both masks at the newest token. the padding mask can be longer than the keys,
        # or leave out the cached tokens in front, which 0 keeps visible
        input_padding_mask = input_padding_mask[..., -kv_len:]
        num_missing = kv_len - input_padding_mask.size(-1)
        input_padding_mask = torch.nn.functional.pad(
            input_padding_mask, (num_missing, 0), value=0.0)

        combined_mask = causal_window_mask + input_padding_mask

        # letting each token see itself, even if it is padding. a padding token with only
        # padding in its window would see nothing, and softmax over only -inf gives NaN
        own_position = k_positions == q_positions  # [q_len, kv_len]
        return combined_mask.masked_fill(own_position, 0.0)
