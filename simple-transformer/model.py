"""
Multi-head attention and a padding mask, 2 building blocks from "Attention Is All You Need".

This is not a full transformer. It has no positional encoding, feed-forward layer,
layer norm or decoder.

Run the tests from this folder with `python -m pytest test_multi_head_attention.py`.
"""

import torch
import torch.nn as nn
from typing import Optional


def create_padding_mask(input_ids: torch.Tensor, padding_idx: int = 0) -> torch.Tensor:
    """
    Creates a padding mask for multi-head attention based on input token IDs.

    The mask identifies positions in the sequence that correspond to padding tokens.
    Its shape lets it broadcast against the attention scores in MultiHeadAttention.

    Convention:
        - 1.0 : Represents a token that should be attended to (kept).
        - 0.0 : Represents a padding token that should be masked out (ignored).

    Args:
        input_ids (torch.Tensor): A tensor of token IDs with shape
            [batch_size, sequence_length].
        padding_idx (int, optional): The index representing the padding token
            in the vocabulary. Defaults to 0.

    Returns:
        torch.Tensor: A float tensor representing the padding mask with shape
            [batch_size, 1, 1, sequence_length].
    """
    mask = input_ids != padding_idx
    mask = mask.float()

    # adding size-1 dims for num_heads and query_seq_len, so the same key positions
    # are masked for every head and every query
    # [batch_size, sequence_length] -> [batch_size, 1, 1, sequence_length]
    return mask.unsqueeze(1).unsqueeze(2)


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention from "Attention Is All You Need". It works for both
    self-attention and cross-attention.

    Args:
        num_heads (int): Number of attention heads. Must divide d_model.
        d_model (int): Size of each input and output vector. Each head works on
            d_k = d_model // num_heads of it.
        dropout (float): Probability of dropping an attention weight in training.
        qkv_bias (bool, optional): Whether the query, key, value and output
            projections have a bias. Defaults to False.
    """

    def __init__(self, num_heads: int, d_model: int, dropout: float, qkv_bias=False):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.dropout = nn.Dropout(dropout)
        assert (
            d_model % num_heads == 0
        ), f"""
        d_model is not divisible by num_heads.
        Received d_model: {d_model}, num_heads: {num_heads}"""

        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=qkv_bias)
        self.W_k = nn.Linear(d_model, d_model, bias=qkv_bias)
        self.W_v = nn.Linear(d_model, d_model, bias=qkv_bias)
        self.W_o = nn.Linear(d_model, d_model, bias=qkv_bias)

    @staticmethod
    def scaled_dot_product_attention(
        query, key, value, mask=None, dropout: Optional[nn.Dropout] = None
    ):
        """
        Computes softmax(query @ key^T / sqrt(d_k)) @ value.

        Args:
            query (torch.Tensor): Queries with shape [..., q_seq_len, d_k].
            key (torch.Tensor): Keys with shape [..., k_seq_len, d_k].
            value (torch.Tensor): Values with shape [..., k_seq_len, d_k].
            mask (torch.Tensor, optional): Tensor that broadcasts to
                [..., q_seq_len, k_seq_len]. Positions equal to 0 are ignored.
            dropout (nn.Dropout, optional): Dropout applied to the attention weights.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The output with shape
                [..., q_seq_len, d_k], and the attention weights after dropout with
                shape [..., q_seq_len, k_seq_len].
        """
        # [batch, q_seq_len, d_model] @ [batch, d_model, k_seq_len] -> [batch, q_seq_len, k_seq_len]
        # or in case of multihead:
        # [batch, num_heads, q_seq_len, d_k] @ [batch, num_heads, d_k, k_seq_len] -> [batch, num_heads, q_seq_len, k_seq_len]
        attn_scores = query @ key.transpose(-2, -1) / key.shape[-1] ** 0.5

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = torch.softmax(attn_scores, dim=-1)
        if dropout is not None:
            attn_weights = dropout(attn_weights)
        attn = attn_weights @ value
        return attn, attn_weights

    def forward(self, query_input, key_input=None, value_input=None, mask=None):
        """
        Runs self-attention if only query_input is given, otherwise attends from
        query_input to key_input and value_input, which must be given together.

        Args:
            query_input (torch.Tensor): Tensor with shape [batch, q_seq_len, d_model].
            key_input (torch.Tensor, optional): Tensor with shape
                [batch, k_seq_len, d_model]. In cross-attention this is the encoder output.
            value_input (torch.Tensor, optional): Tensor with the same shape as
                key_input. In cross-attention this is also the encoder output.
            mask (torch.Tensor, optional): Tensor that broadcasts to
                [batch, num_heads, q_seq_len, k_seq_len]. Positions equal to 0 are ignored.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The output with shape
                [batch, q_seq_len, d_model], and the attention weights after dropout
                with shape [batch, num_heads, q_seq_len, k_seq_len].
        """
        is_self_attention = key_input is None and value_input is None
        if is_self_attention:
            key_input = query_input
            value_input = query_input

        batch_size, query_seq_len, _ = query_input.shape
        _, key_seq_len, _ = key_input.shape
        _, value_seq_len, _ = value_input.shape

        q = self.W_q(query_input)  # [batch, seq_len, d_model]
        k = self.W_k(key_input)  # [batch, seq_len, d_model]
        v = self.W_v(value_input)  # [batch, seq_len, d_model]

        # [batch, seq_len, d_model] -> [batch, seq_len, num_heads, d_k] -> [batch, num_heads, seq_len, d_k]
        q = q.view(batch_size, query_seq_len, self.num_heads, self.d_k).transpose(1, 2)
        # passing -1 instead of query_seq_len would also work here, since -1 basically
        # means 'please infer the remaining value'

        k = k.view(batch_size, key_seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, value_seq_len, self.num_heads, self.d_k).transpose(1, 2)

        x, attn_weights = MultiHeadAttention.scaled_dot_product_attention(
            query=q, key=k, value=v, dropout=self.dropout, mask=mask
        )

        # [batch, num_heads, seq_len, d_k] -> [batch, seq_len, num_heads, d_k] -> [batch, seq_len, d_model]
        x = x.transpose(1, 2)
        x = x.contiguous().view(batch_size, query_seq_len, -1)
        x = self.W_o(x)
        return x, attn_weights


def run_transformer_step_simulation():
    """
    Runs self-attention on a small padded batch and prints the attention weights.

    The embeddings go straight into attention. The paper also multiplies them by
    sqrt(d_model) and adds positional encodings first, which this demo skips.
    """
    torch.manual_seed(1793)
    print("--- Simulating a step in a Transformer ---")

    padding_idx = 0
    # [batch, seq_len]
    input_ids_batch = torch.tensor(
        [
            [101, 567, 890, 102, padding_idx, padding_idx, padding_idx],  # Seq len 4
            [101, 432, 102, padding_idx, padding_idx, padding_idx, padding_idx],  # Seq len 3
            [101, 666, 777, 888, 999, 555, 102],  # Seq len 7
        ]
    )

    d_model = 512
    num_heads = 8
    vocab_size = 1000

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.mps.is_available()
        else "cpu"
    )
    input_ids_batch = input_ids_batch.to(device)
    print(f"Running on device: {device}")
    print(f"Input IDs shape: {input_ids_batch.shape}")

    padding_mask = create_padding_mask(input_ids_batch, padding_idx=padding_idx)
    print(f"Padding Mask shape: {padding_mask.shape}")
    print(f"Padding Mask (Batch 1, squeezed): {padding_mask[1].squeeze()}")

    embedding_layer = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx).to(
        device
    )
    # keeping the attention mask even though padding_idx zeroes the padding embeddings,
    # since a zero key scores 0 and softmax still gives a score of 0 some weight
    embeddings = embedding_layer(input_ids_batch)
    print(f"Embeddings shape: {embeddings.shape}")

    mha_layer = MultiHeadAttention(
        num_heads=num_heads, d_model=d_model, dropout=0.1
    ).to(device)

    print("\n--- Applying Multi-Head Self-Attention ---")
    attention_output, attention_weights = mha_layer(
        query_input=embeddings,
        key_input=embeddings,
        value_input=embeddings,
        mask=padding_mask,
    )

    print(f"Attention Output shape: {attention_output.shape}")
    print(f"Attention Weights shape: {attention_weights.shape}")

    print("\n--- Verifying Masking ---")
    # expecting zeros at key positions 3 to 6 for both queries, since those are padding
    print("Attention weights (Batch 1, Head 0, Query Pos 0):")
    print(attention_weights[1, 0, 0, :])
    print("Attention weights (Batch 1, Head 0, Query Pos 2):")
    print(attention_weights[1, 0, 2, :])

    # expecting no zeros without padding, unless dropout happened to pick a weight.
    # dropout is active here and scales the kept weights by 1 / 0.9, so rows may not sum to 1
    print("Attention weights (Batch 2, Head 0, Query Pos 0):")
    print(attention_weights[2, 0, 0, :])


if __name__ == "__main__":
    run_transformer_step_simulation()
