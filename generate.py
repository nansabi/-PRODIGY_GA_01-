import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

model_path = "../model"

tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path)

prompt = "Artificial intelligence"

inputs = tokenizer(prompt, return_tensors="pt")

output = model.generate(
    inputs["input_ids"],
    max_length=100,
    num_return_sequences=1,
    temperature=0.7,
    top_p=0.9,
    do_sample=True # This allows randomness. If you set it to False=>The model always picks the most probable word.Output becomes repetitive and boring.
)

generated_text = tokenizer.decode(output[0], skip_special_tokens=True)

print("\nGenerated Text:\n")
print(generated_text)