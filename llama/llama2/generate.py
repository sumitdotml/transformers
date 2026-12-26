import torch
from model import Llama2
from config import CONFIG
from transformers import AutoTokenizer


def generate_text(model, tokenizer, prompt, max_new_tokens=20, temperature=0.8):
    """
    Continues the prompt one token at a time, and prints each step along the way.

    Args:
        model (Llama2): Model that returns logits and a KV cache.
        tokenizer (PreTrainedTokenizerBase): Tokenizer that belongs to the model.
        prompt (str): Text to continue.
        max_new_tokens (int): Stops after this many new tokens, or earlier at EOS.
        temperature (float): Below 1, likely tokens get even more likely. Must be above 0.

    Returns:
        str: The prompt and the new text.
    """
    print(f"Tokenizing prompt: '{prompt}'")
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    print(f"Prompt token IDs: {input_ids.tolist()}")

    print("Phase 1: Processing prompt...")
    with torch.no_grad():
        logits, past_key_values = model(input_ids=input_ids)
        print("Prompt processed, initial KV cache generated.")

        # taking the logits of the last prompt token, since those predict the first new token
        next_token_logits = logits[:, -1, :]

        probs = torch.softmax(next_token_logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        generated_ids = [next_token.item()]
        print(f"First generated token ID: {next_token.item()}")

        print(f"Phase 2: Generating up to {max_new_tokens -1} more tokens...")
        for i in range(max_new_tokens - 1):
            # checking before the forward pass, because the first new token can already be EOS
            if next_token.item() == tokenizer.eos_token_id:
                print(
                    f"   EOS token ({tokenizer.eos_token_id}) detected. Stopping generation."
                )
                break

            print(f"--- Generating token {i+1}/{max_new_tokens -1} ---")
            print(f"   Input token ID: {next_token.item()}")
            print(f"   Offset: {input_ids.shape[1] + len(generated_ids) - 1}")
            logits, past_key_values = model(
                input_ids=next_token,
                offset=input_ids.shape[1] + len(generated_ids) - 1,
                past_key_values=past_key_values,
            )
            print("   Model forward pass complete for this token.")

            next_token_logits = logits[:, -1, :]
            probs = torch.softmax(next_token_logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            print(f"   Sampled next token ID: {next_token.item()}")

            generated_ids.append(next_token.item())
        print("Token generation loop finished.")

    print(f"Generated token IDs: {generated_ids}")
    # decoding together with the prompt, because the LLaMA tokenizer drops the space in front of
    # the first token it decodes
    text = tokenizer.decode(
        input_ids[0].tolist() + generated_ids, skip_special_tokens=True
    )
    print(f"Decoded output: '{text}'")
    return text


def main():
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

    model = Llama2(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=CONFIG["hidden_size"],
        num_decoder_layers=CONFIG["num_hidden_layers"],
        num_heads=CONFIG["num_attention_heads"],
        num_kv_heads=CONFIG["num_key_value_heads"],
        ffn_dim=CONFIG["intermediate_size"],
        max_seq_len=CONFIG["max_position_embeddings"],
        rope_base=CONFIG["rope_theta"],
        norm_eps=CONFIG["rms_norm_eps"],
    )

    # generating with random weights, since loading the real ones is not implemented yet
    prompt = "Once upon a time in a land far away,"
    generated_text = generate_text(model, tokenizer, prompt)
    print(generated_text)


if __name__ == "__main__":
    main()
