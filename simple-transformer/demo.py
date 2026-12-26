import torch
import torch.nn as nn

from model import MultiHeadAttention, create_padding_mask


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
