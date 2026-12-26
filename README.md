# Transformers

My attempt at trying to implement as many transformer architectures as I can until I reach a level of profound understanding of everything.

## Model Implementations

Following is just the list of models that came to my mind. I have no particular order in which I'm going to implement them. I might end up doing something completely different as well. Just sailing with the flow.

__Notations__

✅: Completed\
❌: Not started\
⌛️: In progress

| Model | Organization | Status |
|-------|-------------|---------|
| [Transformer (2017)](./simple-transformer) | Google | ⏳ |
| [GPT-2](./gpt2) | OpenAI | ✅ |
| [LLaMA2](./llama/llama2) | Meta | ✅ |
| [LLaMA3](./llama/llama3) | Meta | notes only |
| ViT | Google | ❌ |
| BERT | Google | ❌ |
| T5 | Google | ❌ |
| [Mistral-7B-v0.1](./mistral-7b-v0.1) | Mistral AI | ⏳ |
| Mistral-7B-v0.2 | Mistral AI | ❌ |
| DeepSeek-V2 | DeepSeek | ❌ |
| DeepSeek-v3 | DeepSeek | ❌ |
| Gemma-2 | Google | ❌ |
| Gemma-3 | Google | ❌ |
| [Command-A](https://cohere.com/research/papers/command-a-technical-report.pdf) | Cohere | ❌ |

I use [uv](https://docs.astral.sh/uv/) with Python 3.14. I run the scripts from inside each model's folder.

```bash
uv sync
cd mistral-7b-v0.1
uv run python -m scripts.validate_rope
```
