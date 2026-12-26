import torch
import torch.nn as nn
from transformers import GPT2Tokenizer

# using the full name, since "gpt2" would match this folder when run from the repo root
tokenizer = GPT2Tokenizer.from_pretrained("openai-community/gpt2")
input_text = "Another day of waking up"
input_tensor = tokenizer.encode(input_text, return_tensors="pt")

# copying the gpt2 config from the transformers library, with n_embd and n_positions renamed to embed_dim and context_len, and qkv_bias added
# keeping the keys this file never reads for reference only, so editing them (activation_function and layer_norm_epsilon included) changes nothing
config = {
    "activation_function": "gelu_new",
    "qkv_bias": True,
    "attn_pdrop": 0.1,
    "bos_token_id": 50256,
    "embd_pdrop": 0.1,
    "eos_token_id": 50256,
    "initializer_range": 0.02,
    "layer_norm_epsilon": 1e-05,
    "model_type": "gpt2",
    "embed_dim": 768,
    "n_head": 12,
    "n_inner": None,
    "n_layer": 12,
    "context_len": 1024,
    "reorder_and_upcast_attn": False,
    "resid_pdrop": 0.1,
    "scale_attn_by_inverse_layer_idx": False,
    "scale_attn_weights": True,
    "summary_activation": None,
    "summary_first_dropout": 0.1,
    "summary_proj_to_labels": True,
    "summary_type": "cls_index",
    "summary_use_proj": True,
    "transformers_version": "4.50.3",
    "use_cache": True,
    "vocab_size": 50257,
}


class MultiHeadAttention(nn.Module):
    """
    Causal multi-head self-attention, where each position attends only to itself and earlier positions.

    Args:
        d_in (int): The last dimension of the input tensor.
        d_out (int): The last dimension of the output tensor, split evenly across the heads.
        dropout (float): The dropout rate for the attention weights.
        context_length (int): The longest sequence the causal mask covers.
        n_head (int): The number of attention heads.
        qkv_bias (bool): Whether the query, key and value projections have a bias.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        dropout: float,
        context_length: int,
        n_head: int = 12,
        qkv_bias=True,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.n_head = n_head
        self.context_length = context_length

        assert d_out % n_head == 0, "d_out has to be divisible by n_head"

        self.head_dim = d_out // n_head  # same as d_k in the original transformer paper

        self.W_q = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_k = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_v = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_out, d_out)  # same as W_o in the original transformer paper
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, encoded_embedding):
        """
        Args:
            encoded_embedding (torch.Tensor): The input, with shape [batch_size, seq_len, d_in].

        Returns:
            torch.Tensor: The attention output, with shape [batch_size, seq_len, d_out].
        """
        batch_size, seq_len, d_in = encoded_embedding.shape
        q = self.W_q(encoded_embedding)
        k = self.W_k(encoded_embedding)
        v = self.W_v(encoded_embedding)

        # [batch_size, seq_len, d_in] -> [batch_size, seq_len, n_head, head_dim] -> [batch_size, n_head, seq_len, head_dim]
        q = q.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        # [batch_size, n_head, seq_len, head_dim] @ [batch_size, n_head, head_dim, seq_len] -> [batch_size, n_head, seq_len, seq_len]
        attn_scores = q @ k.transpose(-2, -1)

        mask_bool = self.mask.bool()[:seq_len, :seq_len]

        attn_scores_w_causal_mask = torch.masked_fill(
            attn_scores, mask_bool, value=torch.tensor(float("-inf"))
        )

        # [batch_size, n_head, seq_len, seq_len]
        attn_weights = torch.softmax(
            attn_scores_w_causal_mask / q.shape[-1] ** 0.5, dim=-1
        )

        attn_weights = self.dropout(attn_weights)

        # [batch_size, n_head, seq_len, seq_len] @ [batch_size, n_head, seq_len, head_dim] = [batch_size, n_head, seq_len, head_dim]
        output = attn_weights @ v

        # [batch_size, seq_len, n_head, head_dim]
        output = output.transpose(1, 2)

        # [batch_size, seq_len, n_head, head_dim] -> [batch_size, seq_len, d_out]
        output = output.contiguous().view(batch_size, seq_len, self.d_out)

        output = self.out_proj(output)

        return output


class LayerNorm(nn.Module):
    """
    Normalizes each token vector to mean 0 and variance 1, then applies a learned scale and shift.

    Args:
        n_embd (int): The dimension of the input tensor, i.e, the embedding dimension.
    """

    def __init__(self, n_embd):
        super().__init__()
        self.epsilon = 1e-5
        self.scale = nn.Parameter(torch.ones(n_embd))
        self.shift = nn.Parameter(torch.zeros(n_embd))

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): The input, with shape [batch_size, seq_len, n_embd].

        Returns:
            torch.Tensor: The normalized tensor, with the same shape as the input.
        """
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.epsilon)
        return self.scale * norm_x + self.shift


class FeedForward(nn.Module):
    """
    Two linear layers with a GELU in between, applied to each position separately.

    Args:
        n_embd (int): The dimension of the input tensor, i.e, the embedding dimension.
    """

    def __init__(self, n_embd):
        super().__init__()
        self.linear1 = nn.Linear(n_embd, 4 * n_embd)
        self.linear2 = nn.Linear(4 * n_embd, n_embd)
        self.gelu = nn.GELU(approximate="tanh")

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): The input, with shape [batch_size, seq_len, n_embd].

        Returns:
            torch.Tensor: The output, with the same shape as the input.
        """
        return self.linear2(self.gelu(self.linear1(x)))


class TransformerBlock(nn.Module):
    """
    One GPT-2 block, with attention and then a feed forward layer. Each has a LayerNorm before it and a residual connection around it.

    Args:
        config (dict): The model settings, with the same keys as `config` above.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.layer_norm1 = LayerNorm(config["embed_dim"])
        self.dropout_after_mha = nn.Dropout(config["resid_pdrop"])
        self.dropout_after_ffn = nn.Dropout(config["resid_pdrop"])
        # using two dropout rates here. attn_pdrop acts on the attention weights inside MultiHeadAttention, while resid_pdrop acts on the output of the MHA and feed forward layers, before each residual addition
        self.mha = MultiHeadAttention(
            d_in=config["embed_dim"],
            d_out=config["embed_dim"],
            dropout=config["attn_pdrop"],
            context_length=config["context_len"],
            n_head=config["n_head"],
            qkv_bias=config["qkv_bias"],
        )
        self.layer_norm2 = LayerNorm(config["embed_dim"])
        self.ff = FeedForward(config["embed_dim"])

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): The input, with shape [batch_size, seq_len, embed_dim].

        Returns:
            torch.Tensor: The block output, with the same shape as the input.
        """
        ln1_out = self.layer_norm1(x)
        mha_out = self.mha(ln1_out)
        mha_out_dropout = self.dropout_after_mha(mha_out)
        residual1 = x + mha_out_dropout

        ln2_out = self.layer_norm2(residual1)
        ffn_out = self.ff(ln2_out)
        ffn_out_dropout = self.dropout_after_ffn(ffn_out)
        residual2 = residual1 + ffn_out_dropout
        return residual2


class GPT2(nn.Module):
    """
    The full GPT-2 model, from token IDs to logits (one raw score per vocabulary token).

    Args:
        config (dict): The model settings, with the same keys as `config` above.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.token_embed = nn.Embedding(
            num_embeddings=config["vocab_size"], embedding_dim=config["embed_dim"]
        )
        self.pos_encoding = nn.Embedding(
            num_embeddings=config["context_len"], embedding_dim=config["embed_dim"]
        )
        self.embeddings_dropout = nn.Dropout(config["embd_pdrop"])

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config["n_layer"])]
        )

        self.final_layer_norm = LayerNorm(config["embed_dim"])
        self.projection = nn.Linear(
            config["embed_dim"], config["vocab_size"], bias=False
        )

        # tying the output projection to the token embedding, as GPT-2 does. one shared matrix saves 50257 * 768 (about 38.6M) parameters
        self.projection.weight = self.token_embed.weight

        # replacing PyTorch's default init, since nn.Embedding starts at std 1 and the tied projection would turn that into very large logits
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=config["initializer_range"])
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): The token IDs, with shape [batch_size, seq_len]. seq_len can be at most context_len.

        Returns:
            torch.Tensor: The logits, with shape [batch_size, seq_len, vocab_size].
        """
        batch_size, seq_len = x.shape
        device = x.device

        token_embed_out = self.token_embed(x)

        position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        pos_encoding_out = self.pos_encoding(position_ids)

        embeddings = token_embed_out + pos_encoding_out
        embeddings_w_dropout_out = self.embeddings_dropout(embeddings)

        transformer_block_input = embeddings_w_dropout_out
        for block in self.blocks:
            transformer_block_input = block(transformer_block_input)
        transformer_output = transformer_block_input

        layer_norm_out = self.final_layer_norm(transformer_output)

        projection_aka_logits = self.projection(layer_norm_out)

        return projection_aka_logits


if __name__ == "__main__":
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
