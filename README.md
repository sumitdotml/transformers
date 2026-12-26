# Transformers

My attempt at trying to implement as many transformer architectures as I can until I reach a level of profound understanding of everything.

Following is just the list of models that came to my mind. I have no particular order in which I'm going to implement them. I might end up doing something completely different as well. Just sailing with the flow.

| Model | Organization | Status |
|-------|-------------|---------|
| [Transformer (2017)](./simple-transformer) | Google | In progress |
| [GPT-2](./gpt2) | OpenAI | Completed |
| [LLaMA2](./llama/llama2) | Meta | Completed |
| [LLaMA3](./llama/llama3) | Meta | Notes only |
| [Mistral-7B-v0.1](./mistral-7b-v0.1) | Mistral AI | In progress |

I use [uv](https://docs.astral.sh/uv/) with Python 3.14. I run the scripts from inside each model's folder.

```bash
uv sync
cd mistral-7b-v0.1
uv run python -m scripts.validate_rope
```
