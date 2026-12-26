import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
from cache import RollingBufferCache
from mask import SlidingWindowMask
from rope import RoPE


class GroupedQueryAttention(nn.Module):
    """
    Grouped-query attention with a sliding window, as in Mistral 7B.

    Several query heads share one key/value head, RoPE rotates the queries and keys by
    position, and each token sees at most the last `sliding_window` tokens, itself included.

    Args:
        d_model (int): Dimension of the token vectors. Must be divisible by num_heads.
        num_heads (int): Number of query heads.
        num_kv_heads (int): Number of key/value heads. Must divide num_heads.
        rope_base (float): Base of the RoPE frequencies.
        sliding_window (int): Number of tokens each token can attend to, itself included.
        max_position_embeddings (int): Number of positions RoPE is precomputed for.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        rope_base: float,
        sliding_window: int,
        max_position_embeddings: int,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model is not divisible by num_heads"
        assert (
            num_heads % num_kv_heads == 0
        ), "num_heads should be divisible by num_kv_heads"
        self.d_model = d_model  # hidden_size
        self.num_heads = num_heads  # num_attention_heads
        self.num_kv_heads = num_kv_heads  # num_key_value_heads
        self.rope_base = rope_base  # rope_theta
        self.sliding_window = sliding_window

        self.head_dim = d_model // num_heads
        self.repeats = self.num_heads // self.num_kv_heads

        self.wq = nn.Linear(in_features=d_model,
                            out_features=d_model, bias=False)
        self.wk = nn.Linear(
            in_features=d_model, out_features=num_kv_heads * self.head_dim, bias=False
        )
        self.wv = nn.Linear(
            in_features=d_model, out_features=num_kv_heads * self.head_dim, bias=False
        )
        self.wo = nn.Linear(in_features=d_model,
                            out_features=d_model, bias=False)

        self.apply_rope = RoPE(
            d_model=self.head_dim, max_seq_len=max_position_embeddings, base=rope_base
        )

        self.kv_cache = RollingBufferCache(
            buffer_size=sliding_window,
            kv_dim=self.head_dim,
        )

        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.mask_generator = SlidingWindowMask(sliding_window=sliding_window)

    def forward(
        self,
        x: torch.Tensor,
        offset: int = 0,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Attends from the tokens in x to themselves and to the cached tokens before them.

        Args:
            x (torch.Tensor): Input tensor [batch, seq_len, d_model]
            offset (int): Position of the first token of x in the whole text.
            past_key_value (Tuple[torch.Tensor, torch.Tensor], optional): Cache returned by an
                earlier call, which this call continues from. Without it, offset 0 starts a new
                text and a later offset continues from the last call.
            padding_mask (torch.Tensor, optional): 0 for real tokens and -inf for padding,
                [batch, 1, seq_len or 1, total_len]. It ends at the newest token. If the cached
                tokens include padding, it has to cover them too, because the tokens it leaves
                out count as real.

        Returns:
            Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]: Output tensor
                [batch, seq_len, d_model], and the updated key and value caches, each
                [batch, num_kv_heads, sliding_window, head_dim].
        """
        batch, seq_len, _ = x.shape

        q = self.wq(x)  # [batch, seq_len, d_model]
        k = self.wk(x)  # [batch, seq_len, num_kv_heads * head_dim]
        v = self.wv(x)  # [batch, seq_len, num_kv_heads * head_dim]

        q = q.view(batch, seq_len, self.num_heads, self.head_dim)
        k = k.view(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = v.view(batch, seq_len, self.num_kv_heads,
                   self.head_dim).transpose(1, 2)

        # rotating before the transpose, because RoPE reads dim 1 as the token position.
        # after the transpose dim 1 is num_heads, so the angle would follow the head index
        q = self.apply_rope(q, offset=offset).transpose(1, 2)
        k = self.apply_rope(k, offset=offset).transpose(1, 2)

        # continuing from the cache that was passed, even if this layer still holds another one.
        # that other one can belong to a different text
        if past_key_value is not None:
            self.kv_cache.k_cache, self.kv_cache.v_cache = past_key_value
        elif offset == 0:
            # dropping the last text's cache. in training it still points to the last step's
            # gradient graph, which is already freed
            self.kv_cache.k_cache, self.kv_cache.v_cache = None, None

        current_total_len = offset + seq_len

        # joining before the update, because the cache keeps only the last sliding_window tokens.
        # for tokens 0-4 and a window of 4 it keeps 1-4, so token 0 would have no key to attend to
        k_window, v_window = self.kv_cache.join_past(k, v, current_total_len)
        self.kv_cache.update(k, v, current_total_len)

        # repeating the KV heads, so that each query head has one to work with
        if self.repeats > 1:
            k_expanded = torch.repeat_interleave(
                k_window, repeats=self.repeats, dim=1)
            v_expanded = torch.repeat_interleave(
                v_window, repeats=self.repeats, dim=1)
        else:
            k_expanded = k_window
            v_expanded = v_window

        combined_mask = self.mask_generator.get_mask(
            batch_size=batch,
            q_len=seq_len,
            kv_len=k_expanded.size(2),
            offset=offset,
            input_padding_mask=padding_mask,
            device=x.device,
            dtype=x.dtype,
        )

        q_scaled = q * self.scale
        attn_scores = torch.matmul(q_scaled, k_expanded.transpose(2, 3))
        attn_scores = attn_scores + combined_mask
        attn_weights = torch.softmax(
            attn_scores.float(), dim=-1).to(attn_scores.dtype)
        attn_output = torch.matmul(attn_weights, v_expanded)

        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(
                batch, seq_len, self.d_model)
        )
        output = self.wo(attn_output)

        return output, (self.kv_cache.k_cache, self.kv_cache.v_cache)
