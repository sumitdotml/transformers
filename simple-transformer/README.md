# Simple Transformer

Multi-head attention and a padding mask, 2 building blocks from [Attention Is All You Need](https://arxiv.org/abs/1706.03762). This is not a full transformer. It has no positional encoding, feed-forward layer, layer norm or decoder.

- `model.py` has the attention layer and the padding mask function.
- `demo.py` runs self-attention on a small padded batch and prints the attention weights.
- `padding_mask_practice.ipynb` is where I practiced building the padding mask step by step.

I run these from this folder. The tests need `pytest`.

```bash
python -m demo
python -m pytest test_multi_head_attention.py
```
