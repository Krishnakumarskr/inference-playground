from ollama import show, chat
from transformers import AutoTokenizer

MODEL_QWEN = 'qwen3.5:9b'
HF_MODEL = "Qwen/Qwen3.5-9B"

messages = [
    {
        "role": "user",
        "content": "Explain KV cache in one short paragraph.",
    }
]

tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)

input_ids = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True
)

print(f"Tokenizer length: {len(tokenizer)}")
print(f"Input token count: {len(input_ids)}")
print(f"First token IDs: {input_ids[:20]}")


response = chat(
    model = MODEL_QWEN,
    messages = messages,
    think = False,
    stream = False,
)

print("\nModel output:")
print(response.message.content)

print("\nOllama statistics:")
print(f"Prompt tokens: {response.prompt_eval_count}")
print(f"Generated tokens: {response.eval_count}")