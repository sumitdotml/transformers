# README

## ToC

- [My GPT-2 Implementation: Step-by-Step Forward Pass Documentation](#my-gpt-2-implementation-step-by-step-forward-pass-documentation)
- [Notes](#notes)
    - [On Dropouts](#on-dropouts)
    - [On Embedding Dimensions (768 vs 50257) and Comparison to Original Transformer](#on-embedding-dimensions-768-vs-50257-and-comparison-to-original-transformer)
    - [On the difference between `context_length` and `seq_len`](#on-the-difference-between-context_length-and-seq_len)

---

## My GPT-2 Implementation: Step-by-Step Forward Pass Documentation <a name="my-gpt-2-implementation-step-by-step-forward-pass-documentation"></a>

From the repo root, `python gpt2/model.py` prints the shapes of one forward pass, and `python -m pytest gpt2` runs the tests (after `pip install pytest`).

Here's how I process input data through my GPT-2 model to generate output logits:

### 1. Input Preparation:

First, I take the raw input text (e.g., `"Another day of waking up"`).
I use the pre-trained GPT-2 tokenizer (`tokenizer = GPT2Tokenizer.from_pretrained("openai-community/gpt2")`) to convert this text into a sequence of token IDs.
This gives me an input tensor `x` with the shape `[batch_size, seq_len]`. For my example text, this might look like `tensor([[ 6610, 1110, 286, 23137, 510]])`, having a shape of `[1, 5]`.

### 2. Generating Embeddings:

#### Token Embeddings

I pass the input tensor `x` through my token embedding layer (`self.token_embed = nn.Embedding(...)`). This layer looks up the vector representation for each token ID in its table. The output, `token_embed`, has the shape `[batch_size, seq_len, embed_dim]` (e.g., `[1, 5, 768]`).

#### Positional Embeddings

Since the Transformer architecture doesn't know about token order by itself, I need to add positional information. I use a learned positional embedding layer (`self.pos_encoding = nn.Embedding(config["context_len"], config["embed_dim"])`).

- I first create a tensor of position indices for the current sequence length with `position_ids = torch.arange(seq_len, device=x.device).unsqueeze(0)`, which gives a shape like `[1, seq_len]` (e.g., `[1, 5]`).
- I pass these `position_ids` through the `self.pos_encoding` layer to get the positional embeddings, `pos_encoding`, which will have a shape like `[1, seq_len, embed_dim]` (e.g., `[1, 5, 768]`).

#### Combining Embeddings

I add the `token_embed` and `pos_encoding` tensors element-wise. PyTorch handles the broadcasting (it reuses the one row of positions for every sequence in the batch), so each token vector gets the vector of its position added to it. The result, `embeddings`, still has the shape `[batch_size, seq_len, embed_dim]`.

### 3. Initial Dropout:

To help prevent overfitting during training, I apply dropout right after combining the embeddings. I pass the embeddings through `self.embeddings_dropout = nn.Dropout(config["embd_pdrop"])`. The output shape remains `[batch_size, seq_len, embed_dim]`. In `eval()` mode, this layer doesn't change the input. I call the result `embeddings_w_dropout`.

### 4. Processing Through Transformer Blocks:

This is the core of the model. The `embeddings_w_dropout` tensor now enters the sequence of Transformer blocks (`self.blocks = nn.ModuleList([...])`).
I iterate through each TransformerBlock in the `self.blocks` list, 12 times for the base GPT-2 model (`config["n_layer"]`).
The output of one block becomes the input for the next block. I call the input to a block `block_input`.

#### Inside a Single Transformer Block (`TransformerBlock.forward(x)`)

(a) Pre-normalization 1. I first apply Layer Normalization (`self.layer_norm1`) to `block_input`. This stabilizes the activations.

(b) Masked multi-head self-attention. The normalized output goes into the `self.mha = MultiHeadAttention(...)` module.

- This module calculates Query (Q), Key (K), and Value (V) projections from the input.
- It computes scaled dot-product attention scores ($Q @ K.T / \sqrt{head\_dim}$).
- It applies the causal mask (`self.mask`) using `torch.masked_fill` to prevent attention to future tokens (setting future scores to -inf).
- It applies dropout (`attn_pdrop`) to the attention weights after the softmax.
- It computes the weighted sum of Value vectors and projects the result back to `embed_dim`.

(c) Residual dropout 1. The output of the MHA module is passed through a dropout layer (`self.dropout_after_mha`, which uses `config["resid_pdrop"]`).

(d) Residual connection 1. I add the result from step (c) back to the original input of the block (`block_input`). This skip connection makes deep networks much easier to train. I call this sum `residual1_output`.

(e) Pre-normalization 2. I apply the second Layer Normalization (`self.layer_norm2`) to `residual1_output`.

(f) Feed-forward network. The normalized output goes into the `self.ff = FeedForward(...)` module. This consists of two linear layers with a GELU activation in between. The first one expands the dimension to `4 * embed_dim` and the second one brings it back.

(g) Residual dropout 2. The output of the FFN module is passed through another dropout layer (`self.dropout_after_ffn` which also uses `config["resid_pdrop"]`).

(h) Residual connection 2. I add the result from step (g) back to the input of the second LayerNorm (`residual1_output`). This is the final output of the Transformer block and has the shape `[batch_size, seq_len, embed_dim]`. This output then serves as the input to the next block in the sequence.

### 5. Final Layer Normalization:

After the data has passed through all `n_layer` Transformer blocks, I apply one final Layer Normalization (`self.final_layer_norm`) to the output of the last block. This keeps the scale of the input to the final projection layer steady.

### 6. Projection to Vocabulary (Logits):

Finally, I take the normalized output from the previous step and pass it through a linear layer (`self.projection = nn.Linear(...)`).

- This layer projects the `embed_dim` dimension up to `vocab_size` (from 768 to 50257).
- The weights of this layer are tied to the weights of the initial token embedding layer (`self.projection.weight = self.token_embed.weight`), so both layers share one matrix.
- The output of this layer is the final result of the model, called the logits. It has the shape `[batch_size, seq_len, vocab_size]`. Each value `logits[b, t, v]` represents the model's raw, unnormalized prediction score for token `v` being the next token following the token at position `t` in batch `b`. These logits can then be used (often with softmax) for text generation or passed into a loss function (like CrossEntropyLoss, which typically includes softmax) during training.

---

## Notes <a name="notes"></a>

### On dropouts <a name="on-dropouts"></a>

Dropout is applied in three places in a standard GPT-2 model, each with its own setting (all three are 0.1 in my config):

- Attention weight dropout (`attn_pdrop`) is applied inside the MultiHeadAttention module, directly to the attention weights after the softmax but before multiplying by the Value vectors. My [MultiHeadAttention class](model.py#L115) uses `self.dropout` (initialized with `attn_pdrop`) for this purpose.
- Residual path dropout (`resid_pdrop`) is applied after the main operation of each sub-layer (MHA and FFN) within the TransformerBlock, but before adding the result back to the residual pathway (the skip connection). My [TransformerBlock class](model.py#L195-L196) does this with `self.dropout_after_mha` and `self.dropout_after_ffn`, both initialized with `resid_pdrop`.
- Embedding dropout (`embd_pdrop`) is applied once, right after the token embeddings and positional embeddings have been summed together, before the input goes into the first TransformerBlock. My [GPT2 class](model.py#L283) does this in its `forward` method with `self.embeddings_dropout`.

### On Embedding Dimensions (768 vs 50257) and Comparison to Original Transformer <a name="on-embedding-dimensions-768-vs-50257-and-comparison-to-original-transformer"></a>

The embedding dimensions are 768 throughout the whole process in GPT-2 and reach 50257 at the very end (due to [final nn.Linear projection](model.py#L252) having `vocab_size` as its output size). The original transformer kept 512 (`d_model`) from the embedding step to the end of the decoder stack, and then also projected to its vocabulary size. So why does GPT-2 go from 768 to 50257?

The internal dimension is `embed_dim = 768`. From the initial combined embeddings through all 12 Transformer blocks and the final LayerNorm, the tensor shape for each token's representation is `[batch_size, seq_len, 768]`. This 768 is the model's internal working dimension (`d_model` in the original paper's terminology, `embed_dim` in my config).

This dimension is how much room the model has to represent a token and its context. All the core components (MHA, FFN, LayerNorm) are designed to operate on vectors of this size and produce output vectors of the same size. This is why the blocks can be stacked, since the output of one block is a valid input for the next. As data flows through the layers, these 768 numbers pick up more and more of the context around the token, but the size of the representation space for each token remains constant.

The final projection goes to `vocab_size = 50257`. The very last step uses:

```python
self.projection = nn.Linear(config["embed_dim"], config["vocab_size"], bias=False)
```

The goal of GPT-2 (as a generative language model) is to predict the next token in the sequence. To do this, for each position in the input sequence, it needs to produce a score for every possible token in its vocabulary. The vocabulary size for GPT-2 is 50257. Therefore, the final linear layer takes the final 768-dimensional representation of each token (which holds what the model has picked up from the context) and projects it into a 50257-dimensional vector. Each element in this vector corresponds to a token in the vocabulary, and its value (the logit) is the model's raw score for this token coming next. Softmax turns these scores into probabilities.

The original Transformer paper used `d_model=512`, but the principle was the same. The encoder and decoder stacks maintained the 512 dimension internally. The very final step of the original Transformer's decoder also involved a linear layer that projected the 512-dimensional output vectors to the vocabulary size to produce logits for the next token prediction.

Therefore, my GPT-2 implementation follows the same pattern as the original Transformer here. It keeps a constant internal dimension (`d_model/embed_dim`) through the blocks, and only projects to the vocabulary size (`vocab_size`) at the very end to get the prediction scores (`logits`). The specific numbers (768 vs 512, 50257 vs about 37000 for the original paper's English-German model) have changed, but the concept hasn't.

> [!NOTE]
> In short, the model works internally with 768-dimensional vectors. Only at the final step does it map them to scores across the entire vocabulary (50257 options) to make its next-token prediction.

### On the difference between `context_length` and `seq_len` <a name="on-the-difference-between-context_length-and-seq_len"></a>

The original Transformer paper had no fixed `context_length`. Its 512 was `d_model`, and its position encodings came from a sine and cosine formula that works for any position. GPT-2 learns one vector per position instead, so it needs a maximum (1024, up from 512 in GPT-1). Why do we have two different parameters in GPT-2 (fixed `context_length` of 1024 and variable `seq_len`)?

#### `context_length` (e.g., 1024), the maximum capacity

This is a fixed parameter defined when I initialize the model (`__init__`). It sets the longest sequence the model can handle.

Why is it needed? Two components are created with a fixed size:

- The positional embeddings (`self.pos_encoding`) are an `nn.Embedding` layer. It needs to know the maximum number of positions it might ever need to provide an embedding for, so it's created with `config["context_len"]` rows (`nn.Embedding(config["context_len"], config["embed_dim"])`). It holds 1024 unique positional vectors.
- For the causal attention mask (`self.mask`), I pre-compute the upper triangular mask using `torch.ones(context_length, context_length)`. Doing this once in `__init__` and storing it in a buffer is cheaper than recreating it on every forward pass. This buffer holds the mask pattern for the largest possible attention matrix the model might encounter.

I can think of `context_length` as the number of seats built into a theater. The theater is constructed with a fixed maximum capacity (1024 seats).

#### `seq_len` (e.g., 5), the actual input length

This value depends on the input tensor I pass in, and it's read from `input_tensor.shape[1]`. It is the actual number of tokens in the sequence(s) being processed right now.

Why is it needed? Real-world text comes in all lengths. Padding every input to exactly 1024 tokens would waste a lot of computation, so the model works with the actual length of the input it receives.

How is it used?

- For the positional embeddings, I only look up the positions actually present. `torch.arange(seq_len, ...)` generates indices from 0 to `seq_len-1`, and these are used to query the `self.pos_encoding` table.
- For the causal attention mask, I slice the pre-computed full mask to fit the current sequence length with `self.mask.bool()[:seq_len, :seq_len]`. The slice then has the same `[seq_len, seq_len]` shape as the attention scores ($Q @ K.T$).

I can think of `seq_len` as the number of people who actually came to the theater for tonight's show (5 people). I only need to interact with those 5 people and manage their seating/interactions, even though the theater could hold 1024.

The original paper put sentence pairs of similar length into the same batch, so its inputs varied in length too. Self-attention itself works for any length. The maximum in GPT-2 comes from its position table, which has only 1024 rows. A single input shorter than that needs no padding. Inputs of different lengths in the same batch still do, since all rows of a tensor share one `seq_len`.

> [!NOTE]
> In short, `context_length` is the fixed limit, and it sets the size of the position table and the mask. `seq_len` is the actual length of the current input, and the forward pass uses it to take only the part of the table and the mask it needs.
