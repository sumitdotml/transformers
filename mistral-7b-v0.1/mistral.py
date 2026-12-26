from typing import Optional, Tuple

import torch
import torch.nn as nn
from block import MistralDecoderBlock
from rmsnorm import RMSNorm


class Mistral(nn.Module):
    """
    The Mistral 7B architecture, from token IDs to logits.

    Args:
        vocab_size (int): Number of tokens in the vocabulary.
        hidden_dim (int): Dimension of the token vectors.
        max_positional_embeddings (int): Number of positions RoPE is precomputed for.
        eps (float): Epsilon for all RMSNorms.
        rope_base (float): Base of the RoPE frequencies.
        sliding_window (int): Number of tokens each token can attend to, itself included.
        ffn_dim (int): Inner dimension of the feed-forward networks.
        num_blocks (int): Number of decoder blocks.
        num_heads (int): Number of query heads.
        num_kv_heads (int): Number of key/value heads.
        tie_word_embeddings (bool): Whether the output head reuses the embedding weights.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        max_positional_embeddings: int,
        eps: float,
        rope_base: float,
        sliding_window: int,
        ffn_dim: int,
        num_blocks: int,
        num_heads: int,
        num_kv_heads: int,
        tie_word_embeddings: bool = False,
    ):
        super().__init__()

        self.input_embedding = nn.Embedding(
            num_embeddings=vocab_size, embedding_dim=hidden_dim
        )
        self.blocks = nn.ModuleList(
            [
                MistralDecoderBlock(
                    hidden_dim=hidden_dim,
                    max_positional_embeddings=max_positional_embeddings,
                    eps=eps,
                    rope_base=rope_base,
                    sliding_window=sliding_window,
                    ffn_dim=ffn_dim,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                )
                for _ in range(num_blocks)
            ]
        )

        self.vocab_size = vocab_size
        self.final_norm = RMSNorm(d_model=hidden_dim, eps=eps)
        self.lm_head = nn.Linear(
            in_features=hidden_dim, out_features=vocab_size, bias=False
        )

        self.sliding_window = sliding_window

        if tie_word_embeddings is True:
            self.lm_head.weight = self.input_embedding.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        offset: int = 0,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
    ) -> Tuple[torch.Tensor, Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]:
        """
        Predicts the next token at each position of input_ids.

        Args:
            input_ids (torch.Tensor): Token IDs [batch_size, seq_len]
            padding_mask (torch.Tensor, optional): 0 for real tokens and -inf for padding,
                [batch_size, 1, seq_len or 1, total_len]. It ends at the newest token. If the
                cached tokens include padding, it has to cover them too. Attention adds the
                causal and sliding window masks itself.
            offset (int): Position of the first token of input_ids in the whole text.
            past_key_values (Tuple[Tuple[torch.Tensor, torch.Tensor], ...], optional): Caches
                returned by an earlier call, one key and value pair per block.

        Returns:
            Tuple[torch.Tensor, Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]: Logits
                [batch_size, seq_len, vocab_size], and the updated caches.
        """
        x = self.input_embedding(input_ids)

        is_prompt_processing = past_key_values is None

        new_caches = []

        for i, decoder_block in enumerate(self.blocks):
            layer_past_kv_cache = (
                past_key_values[i] if not is_prompt_processing else None
            )

            x, current_kv_cache = decoder_block(
                x,
                padding_mask=padding_mask,
                offset=offset,
                past_key_value=layer_past_kv_cache,
            )

            new_caches.append(current_kv_cache)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        returned_cache = tuple(new_caches)
        return logits, returned_cache
