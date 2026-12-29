from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL)

lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype="auto", device_map="mps")

print(f"No.of parameters {lm.num_parameters()}")
print(f"\nModel dType: {lm.dtype}")
print(f"\nTokenizer length: {len(tokenizer)}")
print(f"Model device: {lm.device}")
print(f"\n Memory allocated: {torch.mps.current_allocated_memory()}")


messages = [{"role": "user", "content": "Explain physics in one short sentence."}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to("mps")

with torch.no_grad():
    output_ids = lm.generate(
        **inputs,
        max_new_tokens=60,
        do_sample=True,
        temperature=1,
        top_p=0.9,
    )

#Slice off the prompt tokens and decode only the newly generated response
new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
