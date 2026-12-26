# LLaMA3

It turns out that the LLaMA3 architecture is almost identical to that of LLaMA2. lol

The blocks are the same (RMSNorm, RoPE, attention with a KV cache, SwiGLU), and what changes for the 8B model compared to LLaMA2 7B is mostly the config:

- The tokenizer is a new one based on tiktoken, with a vocabulary of 128256 tokens instead of 32000.
- It uses grouped-query attention with 8 key/value heads for 32 query heads. LLaMA2 7B has 32 of both.
- The RoPE base is 500000 instead of 10000.
- The FFN dimension is 14336 instead of 11008, and the context length is 8192 instead of 4096.

Idk whether I'll rewrite this whole architecture code again. Maybe I'll focus more on the inference part using my LLaMA2 implementation code and use it to load the LLaMA3 weights on Hugging Face. But I'll do that later. If you want to see the architecture code, you can check out [LLaMA2](../llama2). Its `Llama2` class takes all the numbers above as arguments.

## Resources

- [Building LlaMA3 from scratch by Lightning AI](https://lightning.ai/fareedhassankhan12/studios/building-llama-3-from-scratch?section=featured)
- [Decoding LLaMA3: An explainer for tinkerers](https://hasgeek.com/simrathanspal/the-llama3-guide/sub/decoding-llama3-part-1-intro-to-llama3-RCehJkfUH348ryim1x6PLN)
- [Deep dive into LlaMA3 by hand](http://medium.com/data-science/deep-dive-into-llama-3-by-hand-%EF%B8%8F-6c6b23dc92b2)

