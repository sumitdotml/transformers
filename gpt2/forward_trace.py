import torch
from transformers import GPT2Tokenizer

from model import GPT2, config


def tokenize(text):
    """
    Turns a text into GPT-2 token IDs.

    Args:
        text (str): The text to tokenize.

    Returns:
        torch.Tensor: The token IDs, with shape [1, seq_len].
    """
    # using the full name, since plain "gpt2" would load a local folder with that name (like this one) if there is one
    tokenizer = GPT2Tokenizer.from_pretrained("openai-community/gpt2")
    return tokenizer.encode(text, return_tensors="pt")


if __name__ == "__main__":
    input_text = "Another day of waking up"
    input_tensor = tokenize(input_text)

    print("--- Starting GPT-2 Forward Pass Trace ---")

    print(f"\n1. Input:")
    print(f"  Input Text: '{input_text}'")
    print(f"  Input Tensor (Token IDs): {input_tensor}")
    print(f"  Input Tensor Shape: {input_tensor.shape} (Batch Size, Sequence Length)")

    print(f"\n2. Model Instantiation:")
    gpt2 = GPT2(config)
    gpt2.eval()  # turning dropout off, so the trace and the full pass compute the same values
    print(f"  Instantiated GPT2 model with {config['n_layer']} layers.")
    device = input_tensor.device
    gpt2.to(device)
    print(f"  Model moved to device: {device}")

    print(f"\n3. Embeddings:")
    batch_size, seq_len = input_tensor.shape
    print(f"  Batch Size: {batch_size}, Sequence Length: {seq_len}")

    token_embeddings = gpt2.token_embed(input_tensor)
    print(
        f"  Token Embeddings shape: {token_embeddings.shape} (Batch, SeqLen, EmbedDim)"
    )

    position_ids = torch.arange(seq_len, device=device).unsqueeze(
        0
    )  # Shape: (1, SeqLen)
    positional_embeddings = gpt2.pos_encoding(
        position_ids
    )  # Shape: (1, SeqLen, EmbedDim)
    print(f"  Position IDs shape: {position_ids.shape}")
    print(f"  Positional Embeddings shape: {positional_embeddings.shape}")

    combined_embeddings = token_embeddings + positional_embeddings
    print(
        f"  Combined Embeddings shape (Token + Positional): {combined_embeddings.shape}"
    )

    embeddings_after_dropout = gpt2.embeddings_dropout(combined_embeddings)
    print(f"  Embeddings after Dropout shape: {embeddings_after_dropout.shape}")

    print(f"\n4. Transformer Blocks (Tracing First Block in Detail):")
    block_input = embeddings_after_dropout
    first_block = gpt2.blocks[0]

    print(f"  --- First Block Internal Trace ---")
    print(f"    Input to Block 1 shape: {block_input.shape}")

    ln1_output = first_block.layer_norm1(block_input)
    print(f"    Output of LayerNorm1 shape: {ln1_output.shape}")

    mha_output = first_block.mha(ln1_output)
    print(f"    Output of MHA shape: {mha_output.shape}")

    mha_output_dropout = first_block.dropout_after_mha(mha_output)
    print(f"    Output after MHA Dropout shape: {mha_output_dropout.shape}")

    residual1_output = block_input + mha_output_dropout
    print(f"    Shape after 1st Residual Add: {residual1_output.shape}")

    ln2_output = first_block.layer_norm2(residual1_output)
    print(f"    Output of LayerNorm2 shape: {ln2_output.shape}")

    ffn_output = first_block.ff(ln2_output)
    print(f"    Output of FFN shape: {ffn_output.shape}")

    ffn_output_dropout = first_block.dropout_after_ffn(ffn_output)
    print(f"    Output after FFN Dropout shape: {ffn_output_dropout.shape}")

    block_output = residual1_output + ffn_output_dropout
    print(f"    Output of Block 1 shape: {block_output.shape}")
    print(f"  --- End First Block Internal Trace ---")

    print(f"\n  Calculating output after all {config['n_layer']} blocks...")
    current_block_output = embeddings_after_dropout
    for i, block in enumerate(gpt2.blocks):
        current_block_output = block(current_block_output)
        print(f"    Shape after block {i+1}: {current_block_output.shape}")
    all_blocks_output = current_block_output
    print(
        f"  Output shape after ALL {config['n_layer']} blocks: {all_blocks_output.shape}"
    )

    print(f"\n5. Final Layers:")

    final_ln_output = gpt2.final_layer_norm(all_blocks_output)
    print(f"  Output of Final LayerNorm shape: {final_ln_output.shape}")

    logits = gpt2.projection(final_ln_output)
    print(
        f"  Output of Final Projection (Logits) shape: {logits.shape} (Batch, SeqLen, VocabSize)"
    )

    print(f"\n6. Full Model Forward Pass Output:")
    with torch.no_grad():
        full_output = gpt2(input_tensor)
    print(f"  Shape returned by gpt2.forward(input_tensor): {full_output.shape}")
    print(
        f"  Does final traced shape match full forward pass shape? {logits.shape == full_output.shape}"
    )

    print("\n--- End GPT-2 Forward Pass Trace ---")
