import math
from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class RoPE(nn.Module):
    """
    Rotary position embedding, which rotates pairs of features by an angle that grows with the
    token position.

    Args:
        d_model (int): Dimension of the features RoPE is applied to (head_dim in attention).
            Must be even.
        max_seq_len (int): Maximum sequence length for precomputation.
        base (float): The base used in the positional encoding calculation.
    """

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
        self.d = d_model // 2

        # starting on the CPU, since forward moves both to the device of its input
        self.cos_cached, self.sin_cached = self.RoPEFrequencyCache(
            self.d_model, self.max_seq_len, self.base, device=torch.device("cpu")
        )

    @staticmethod
    def RoPEFrequencyCache(
        d_model: int, max_seq_len: int, base: float, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Precomputes the cosine and sine frequencies for RoPE.

        Args:
            d_model (int): Dimension of the embeddings.
            max_seq_len (int): Maximum sequence length.
            base (float): The base used in the positional encoding calculation.
            device (torch.device): The torch device to create tensors on.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Tensors containing precomputed cos and sin values
                                              of shape (max_seq_len, d_model / 2).
        """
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

    @staticmethod
    def apply_rope(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """
        Rotates each pair (2j, 2j+1) of the last dimension by the angle of its position.

        Args:
            x (torch.Tensor): Input tensor, shape (batch, seq_len, dim) or
                (batch, seq_len, heads, dim).
            cos (torch.Tensor): Precomputed cosine values of the positions in x,
                shape (seq_len, dim/2).
            sin (torch.Tensor): Precomputed sine values, same shape as cos.

        Returns:
            torch.Tensor: Rotated tensor, same shape as x.
        """
        # adding size-1 dims, so that every batch item and head gets the same rotation.
        # for x=(b, s, h, d), cos goes from (s, d/2) to (1, s, d/2) to (1, s, 1, d/2).
        # for x=(b, s, d), it stops at (1, s, d/2)
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
        for _ in range(x.ndim - 3):
            cos = cos.unsqueeze(-2)
            sin = sin.unsqueeze(-2)

        x_even = x[..., 0::2]  # Shape: (batch, seq_len, ..., d/2)
        x_odd = x[..., 1::2]  # Shape: (batch, seq_len, ..., d/2)

        x_rotated_even = x_even * cos - x_odd * sin
        x_rotated_odd = x_even * sin + x_odd * cos

        # interleaving (i.e., merging) the dimensions again
        x_rotated = torch.empty_like(x)
        x_rotated[..., 0::2] = x_rotated_even
        x_rotated[..., 1::2] = x_rotated_odd

        return x_rotated

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """
        Forward pass applying RoPE across the sequence dimension.

        Args:
            x (torch.Tensor): Input tensor, shape (Batch, SeqLen, ..., Dim).
                              The last dimension must be self.d_model. RoPE is applied
                              positionally along the SeqLen dimension.

            offset (int): The starting absolute position index for the sequence `x`.
                          Defaults to 0 (for processing prompts or full sequences).
                          Used during generation with KV caching.

        Returns:
            torch.Tensor: Output tensor with RoPE applied, same shape as x.
        """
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

        cos_values = self.cos_cached[offset : offset + seq_len]  # Shape: (seq_len, d/2)
        sin_values = self.sin_cached[offset : offset + seq_len]  # Shape: (seq_len, d/2)

        return self.apply_rope(x, cos_values, sin_values)


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization

    Args:
        d_model (int): The dimension of the model.
        eps (float): A small constant to avoid division by zero.

    Formula (as per the paper https://arxiv.org/pdf/1910.07467, page 3):
        ```
        RMS(x) = sqrt(1/n * sum((x_i)**2 for i in 1..n) + eps) # where x_i is the i-th element of x
        x_norm = (x / RMS(x)) * γ
        where γ (gamma) = a learnable parameter, can be initialized to 1 (in case of torch tensor, can be initialized to torch.ones(d_model))
        ```
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d_model))  # called gamma in the paper

    def _RMS(self, x: torch.Tensor) -> torch.Tensor:
        # adding self.eps inside the root, so that an all-zero x is not divided by zero
        root_mean_square = torch.sqrt(
            torch.sum(x**2, dim=-1, keepdim=True) / x.shape[-1] + self.eps
        )
        return root_mean_square

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalizes x over its last dimension.

        Args:
            x (torch.Tensor): Input tensor [..., d_model]

        Returns:
            torch.Tensor: The normalized tensor, same shape as x.
        """
        return (x / self._RMS(x)) * self.scale


class GroupedMultiQueryAttention(nn.Module):
    """
    Grouped-query attention, where several query heads share one key/value head.

    With num_kv_heads equal to num_heads this is normal multi-head attention, which is what
    LLaMA2 7B uses.

    Args:
        hidden_dim (int): Dimension of the token vectors. Must be divisible by num_heads.
        num_heads (int): Number of query heads.
        num_kv_heads (int): Number of key/value heads. Must divide num_heads.
        max_seq_len (int): Number of positions RoPE is precomputed for.
        rope_base (float): Base of the RoPE frequencies.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_kv_heads: int,
        max_seq_len: int,
        rope_base: float,
    ) -> None:
        super().__init__()
        assert (
            hidden_dim % num_heads == 0
        ), "hidden_dim (or d_model) should be divisible by num_heads"

        assert (
            num_heads % num_kv_heads == 0
        ), "num_heads should be divisible by num_kv_heads since this is a GQA"

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_dim // num_heads
        self.queries_per_kv_head = num_heads // num_kv_heads

        self.W_q = nn.Linear(
            in_features=hidden_dim, out_features=hidden_dim, bias=False
        )
        self.W_k = nn.Linear(
            in_features=hidden_dim,
            out_features=num_kv_heads * self.head_dim,
            bias=False,
        )
        self.W_v = nn.Linear(
            in_features=hidden_dim,
            out_features=num_kv_heads * self.head_dim,
            bias=False,
        )
        self.W_o = nn.Linear(
            in_features=hidden_dim, out_features=hidden_dim, bias=False
        )
        self.rope = RoPE(d_model=self.head_dim, max_seq_len=max_seq_len, base=rope_base)

    def forward(
        self,
        x: torch.Tensor,
        offset: int = 0,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Attends from the tokens in x to themselves and to the cached tokens before them.

        Args:
            x (torch.Tensor): Input tensor [batch, seq_len_curr, hidden_dim]
            offset (int): Position of the first token of x in the whole text.
            past_key_value (Tuple[torch.Tensor, torch.Tensor], optional): Cached keys and
                values, each [batch, num_kv_heads, seq_len_cache, head_dim].
            attention_mask (torch.Tensor, optional): 0 where a token cannot attend. Anything
                that broadcasts to [batch, num_heads, seq_len_curr, seq_len_total], or
                [batch, seq_len_total], which hides the same tokens from every query. Later
                tokens stay visible unless this mask hides them.

        Returns:
            Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]: Output tensor
                [batch, seq_len_curr, hidden_dim], and the keys and values of all tokens so far.
        """
        batch, seq_len, _ = x.shape  # [batch, seq_len_curr, hidden_dim]
        q = self.W_q(x)  # [batch, seq_len_curr, hidden_dim]
        k = self.W_k(x)  # [batch, seq_len_curr, num_kv_heads * head_dim]
        v = self.W_v(x)  # [batch, seq_len_curr, num_kv_heads * head_dim]

        # [batch, seq_len_curr, hidden_dim] -> [batch, seq_len_curr, num_heads, head_dim]
        q = q.view(batch, seq_len, self.num_heads, self.head_dim)

        # [batch, seq_len_curr, num_kv_heads * head_dim] -> [batch, seq_len_curr, num_kv_heads, head_dim]
        k = k.view(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = v.view(batch, seq_len, self.num_kv_heads, self.head_dim)

        # rotating before the transpose, because RoPE reads dim 1 as the token position.
        # after the transpose dim 1 is num_heads, so the angle would follow the head index
        q = self.rope(q, offset=offset)  # [batch, seq_len_curr, num_heads, head_dim]
        k = self.rope(k, offset=offset)  # [batch, seq_len_curr, num_kv_heads, head_dim]

        q = q.transpose(1, 2)  # [batch, num_heads, seq_len_curr, head_dim]
        k = k.transpose(1, 2)  # [batch, num_kv_heads, seq_len_curr, head_dim]
        v = v.transpose(1, 2)  # [batch, num_kv_heads, seq_len_curr, head_dim]

        cache_k, cache_v = (
            past_key_value if past_key_value is not None else (None, None)
        )
        if cache_k is not None:
            # joining along dim 2, which is the sequence length

            # k shape before: [batch, num_kv_heads, seq_len_curr, head_dim]
            # cache_k shape: [batch, num_kv_heads, seq_len_cache, head_dim]
            k = torch.cat([cache_k, k], dim=2)

            # v shape before: [batch, num_kv_heads, seq_len_curr, head_dim]
            # cache_v shape: [batch, num_kv_heads, seq_len_cache, head_dim]
            v = torch.cat([cache_v, v], dim=2)

            # k, v shape after: [batch, num_kv_heads, seq_len_total, head_dim]
            # (where seq_len_total = seq_len_curr + seq_len_cache)

        # this current_key_value will be passed back as past_key_value for the next generation step
        current_key_value = (k, v)

        # since the num_heads in q is not the same as the num_kv_heads in k and v, I need to match them
        # for instance, if num_heads = 8 and num_kv_heads = 4, I repeat each of the 4 KV heads twice
        k_repeated = k.repeat_interleave(
            self.queries_per_kv_head, dim=1
        )  # [batch, num_kv_heads, seq_len_total, head_dim] -> [batch, num_heads, seq_len_total, head_dim]
        v_repeated = v.repeat_interleave(
            self.queries_per_kv_head, dim=1
        )  # [batch, num_kv_heads, seq_len_total, head_dim] -> [batch, num_heads, seq_len_total, head_dim]

        # q shape: [batch, num_heads, seq_len_curr, head_dim]
        # k_repeated transposed shape: [batch, num_heads, head_dim, seq_len_total]

        # attn_scores shape: [batch, num_heads, seq_len_curr, seq_len_total]
        attn_scores = (q @ torch.transpose(k_repeated, -1, -2)) / math.sqrt(
            self.head_dim
        )

        if attention_mask is not None:
            # reshaping mask from [batch, seq_len_total] to [batch, 1, 1, seq_len_total]
            # for proper broadcasting with attn_scores [batch, num_heads, seq_len_curr, seq_len_total]
            if attention_mask.dim() == 2:
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)

            attn_scores = attn_scores.masked_fill(attention_mask == 0, float("-inf"))

        # attn_weight shape: [batch, num_heads, seq_len_curr, seq_len_total]
        attn_weight = torch.softmax(attn_scores, dim=-1)

        # v_repeated shape: [batch, num_heads, seq_len_total, head_dim]
        # output shape: [batch, num_heads, seq_len_curr, head_dim]
        output = attn_weight @ v_repeated

        # [batch, num_heads, seq_len_curr, head_dim] -> [batch, seq_len_curr, num_heads, head_dim]
        output = output.transpose(1, 2).contiguous()

        # [batch, seq_len_curr, num_heads, head_dim] -> [batch, seq_len_curr, hidden_dim]
        output = output.view(batch, seq_len, self.hidden_dim)

        output = self.W_o(output)  # [batch, seq_len_curr, hidden_dim]

        return output, current_key_value


class DecoderBlock(nn.Module):
    """
    One LLaMA2 layer, made of attention and a SwiGLU feed-forward network.

    Each of the two gets a normalized input, and its output is added back to the input it had
    before the normalization.

    Args:
        hidden_dim (int): Dimension of the token vectors.
        num_heads (int): Number of query heads.
        num_kv_heads (int): Number of key/value heads.
        ffn_dim (int): Inner dimension of the feed-forward network.
        max_seq_len (int): Number of positions RoPE is precomputed for.
        rope_base (float): Base of the RoPE frequencies.
        norm_eps (float): Epsilon for both RMSNorms.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_kv_heads: int,
        ffn_dim: int,
        max_seq_len: int,
        rope_base: float,
        norm_eps: float,
    ) -> None:
        super().__init__()

        self.attn_norm = RMSNorm(d_model=hidden_dim, eps=norm_eps)
        self.attention = GroupedMultiQueryAttention(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
        )

        self.ffn_norm = RMSNorm(d_model=hidden_dim, eps=norm_eps)

        # 3 nn.Linear layers for the SwiGLU FFN
        self.w_gate = nn.Linear(
            in_features=hidden_dim, out_features=ffn_dim, bias=False
        )
        self.w_up = nn.Linear(in_features=hidden_dim, out_features=ffn_dim, bias=False)
        self.w_down = nn.Linear(
            in_features=ffn_dim, out_features=hidden_dim, bias=False
        )

    def forward(
        self,
        x: torch.Tensor,
        offset: int = 0,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Runs the tokens through attention and the feed-forward network.

        Args:
            x (torch.Tensor): Input tensor [batch, seq_len, hidden_dim]
            offset (int): Position of the first token of x in the whole text.
            past_key_value (Tuple[torch.Tensor, torch.Tensor], optional): Cached keys and
                values of this layer.
            attention_mask (torch.Tensor, optional): 0 where a token cannot attend.

        Returns:
            Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]: Output tensor
                [batch, seq_len, hidden_dim], and the updated cache of this layer.
        """
        residual = x
        normalized_x = self.attn_norm(x)

        attn_output, current_key_value = self.attention(
            normalized_x,
            offset=offset,
            past_key_value=past_key_value,
            attention_mask=attention_mask,
        )

        h = residual + attn_output  # h here is also called the "hidden state"

        residual = h
        normalized_h = self.ffn_norm(h)  # FFN pre-normalization

        gate_projection = self.w_gate(normalized_h)  # Input to SiLU gate
        up_projection = self.w_up(normalized_h)  # Content to be gated

        activated_gate = F.silu(gate_projection)

        gated_content = activated_gate * up_projection

        ffn_output = self.w_down(gated_content)

        out = residual + ffn_output

        return out, current_key_value


class Llama2(nn.Module):
    """
    The LLaMA2 architecture, from token IDs to logits.

    Args:
        vocab_size (int): Number of tokens in the vocabulary.
        hidden_dim (int): Dimension of the token vectors.
        num_decoder_layers (int): Number of decoder blocks.
        num_heads (int): Number of query heads.
        num_kv_heads (int): Number of key/value heads.
        ffn_dim (int): Inner dimension of the feed-forward networks.
        max_seq_len (int): Number of positions RoPE is precomputed for.
        rope_base (float): Base of the RoPE frequencies.
        norm_eps (float): Epsilon for all RMSNorms.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        num_decoder_layers: int,
        num_heads: int,
        num_kv_heads: int,
        ffn_dim: int,
        max_seq_len: int,
        rope_base: float,
        norm_eps: float,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size, embedding_dim=hidden_dim
        )

        self.decoder_blocks = nn.ModuleList(
            [
                DecoderBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    ffn_dim=ffn_dim,
                    max_seq_len=max_seq_len,
                    rope_base=rope_base,
                    norm_eps=norm_eps,
                )
                for _ in range(num_decoder_layers)
            ]
        )

        self.final_norm = RMSNorm(d_model=hidden_dim, eps=norm_eps)

        # LM head is short for language model head
        self.lm_head = nn.Linear(
            in_features=hidden_dim, out_features=vocab_size, bias=False
        )

        self.max_seq_len = max_seq_len

    def forward(
        self,
        input_ids: torch.Tensor,
        offset: int = 0,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
    ) -> Tuple[torch.Tensor, Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]:
        """
        Predicts the next token at each position of input_ids.

        Args:
            input_ids (torch.Tensor): Token IDs [batch, seq_len]
            offset (int): Position of the first token of input_ids in the whole text. This is
                the number of cached tokens.
            past_key_values (Tuple[Tuple[torch.Tensor, torch.Tensor], ...], optional): Cache
                returned by the last call, one key and value pair per decoder block.

        Returns:
            Tuple[torch.Tensor, Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]: Logits
                [batch, seq_len, vocab_size], and the updated cache.
        """
        # input_ids [batch, seq_len] -> x (i.e., input embeddings) [batch, seq_len, hidden_dim]
        x = self.embedding(input_ids)

        is_prompt_processing = past_key_values is None

        # starting with an empty list even for a prompt, because the prompt's keys and values are
        # what the first generation step continues from
        new_caches = []

        # masking later tokens, since a token that sees the next one can copy it instead of predicting it.
        # row i is the i-th current token. it sees every cached token and the current tokens up to itself
        seq_len = input_ids.shape[1]
        seq_len_cache = 0 if is_prompt_processing else past_key_values[0][0].shape[2]
        causal_mask = torch.ones(
            seq_len, seq_len_cache + seq_len, device=input_ids.device
        ).tril(diagonal=seq_len_cache)
        causal_mask = causal_mask[None, None]  # [1, 1, seq_len_curr, seq_len_total]

        for i, decoder_block in enumerate(self.decoder_blocks):
            layer_past_kv_cache = (
                past_key_values[i] if not is_prompt_processing else None
            )

            x, current_kv_cache = decoder_block(
                x,
                offset=offset,
                past_key_value=layer_past_kv_cache,
                attention_mask=causal_mask,
            )

            new_caches.append(current_kv_cache)

        returned_cache = tuple(new_caches)

        x = self.final_norm(x)
        logits = self.lm_head(x)  # [batch, seq_len, vocab_size]

        return logits, returned_cache
