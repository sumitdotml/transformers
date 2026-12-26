# Transformers

My attempt at trying to implement as many transformer architectures as I can until I reach a level of profound understanding of everything.

## Model Implementations

Following is just the list of models that came to my mind. I have no particular order in which I'm going to implement them. I might end up doing something completely different as well. Just sailing with the flow.

| Model | Organization | Status |
|-------|-------------|---------|
| [Transformer (2017)](./simple-transformer) | Google | In progress |
| [GPT-2](./gpt2) | OpenAI | Completed |
| [LLaMA2](./llama/llama2) | Meta | Completed |
| [LLaMA3](./llama/llama3) | Meta | Notes only |
| ViT | Google | Not started |
| BERT | Google | Not started |
| T5 | Google | Not started |
| [Mistral-7B-v0.1](./mistral-7b-v0.1) | Mistral AI | In progress |
| Mistral-7B-v0.2 | Mistral AI | Not started |
| DeepSeek-V2 | DeepSeek | Not started |
| DeepSeek-v3 | DeepSeek | Not started |
| Gemma-2 | Google | Not started |
| Gemma-3 | Google | Not started |
| [Command-A](https://cohere.com/research/papers/command-a-technical-report.pdf) | Cohere | Not started |

I use [uv](https://docs.astral.sh/uv/) with Python 3.14. I run the scripts from inside each model's folder.

```bash
uv sync
cd mistral-7b-v0.1
uv run python -m scripts.validate_rope
```
