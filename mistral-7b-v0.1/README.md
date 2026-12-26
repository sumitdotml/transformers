# Mistral-7B-v0.1

## Running it

All commands run from this folder. The tests need `pytest` and the illustrations need `matplotlib`.

```bash
python -m pytest                                      # all tests
python -m pytest -s tests/test_attention_cache.py     # also prints the cache and mask tensors
python -m scripts.validate_rope                       # checks RoPE step by step
python -m scripts.rolling_buffer_cache_exercise       # small warm-up for the rolling buffer
python -m illustrations.run --all                     # writes the 3 images into illustrations/
```

`python -m illustrations.run --all --output-dir some/folder` writes the images somewhere else.

## Parameters

These are from the [Mistral 7B paper](https://arxiv.org/abs/2310.06825). `config.py` has the values from Hugging Face, which set the maximum number of positions to 32768 instead of 8192.

| Parameter | Value |
|-----------|-------|
| dim | 4096 |
| n_layers | 32 |
| head_dim | 128 |
| hidden_dim | 14336 |
| n_heads | 32 |
| n_kv_heads | 8 |
| window_size | 4096 |
| context_len | 8192 |
| vocab_size | 32000 |
