from typing import Optional, Tuple

import torch
import torch.nn as nn
from attention import GroupedQueryAttention
from ff import FeedForward
from rmsnorm import RMSNorm


class MistralDecoderBlock(nn.Module):
    """
    One Mistral layer, made of attention and a feed-forward network.

    Each of the two gets a normalized input, and its output is added back to the input it had
    before the normalization.

    Args:
        hidden_dim (int): Dimension of the token vectors.
        eps (float): Epsilon for both RMSNorms.
        num_heads (int): Number of query heads.
        num_kv_heads (int): Number of key/value heads.
        rope_base (float): Base of the RoPE frequencies.
        max_positional_embeddings (int): Number of positions RoPE is precomputed for.
        sliding_window (int): Number of tokens each token can attend to, itself included.
        ffn_dim (int): Inner dimension of the feed-forward network.
    """

    def __init__(
        self,
        hidden_dim: int,
        eps: float,
        num_heads: int,
        num_kv_heads: int,
        rope_base: float,
        max_positional_embeddings: int,
        sliding_window: int,
        ffn_dim: int,
    ) -> None:
        super().__init__()

        self.pre_gqa_norm = RMSNorm(d_model=hidden_dim, eps=eps)
        self.gqa = GroupedQueryAttention(
            d_model=hidden_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            rope_base=rope_base,
            max_position_embeddings=max_positional_embeddings,
            sliding_window=sliding_window,
        )

        self.pre_ffn_norm = RMSNorm(d_model=hidden_dim, eps=eps)
        self.ff = FeedForward(hidden_dim=hidden_dim, ffn_dim=ffn_dim)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        offset: int = 0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Runs the tokens through attention and the feed-forward network.

        Args:
            x (torch.Tensor): Input tensor [batch, seq_len, hidden_dim]
            padding_mask (torch.Tensor, optional): 0 for real tokens and -inf for padding,
                [batch, 1, seq_len or 1, total_len]. Attention adds the causal and sliding
                window masks itself.
            past_key_value (Tuple[torch.Tensor, torch.Tensor], optional): This layer's cache
                from an earlier call.
            offset (int): Position of the first token of x in the whole text.

        Returns:
            Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]: Output tensor
                [batch, seq_len, hidden_dim], and the updated cache of this layer.
        """
        pre_gqa_residual = x
        x = self.pre_gqa_norm(x)
        attn_output, current_key_value = self.gqa(
            x,
            past_key_value=past_key_value,
            offset=offset,
            padding_mask=padding_mask,
        )

        h = attn_output + pre_gqa_residual

        pre_ffn_residual = h

        h = self.pre_ffn_norm(h)
        h = self.ff(h)

        out = h + pre_ffn_residual

        return out, current_key_value
