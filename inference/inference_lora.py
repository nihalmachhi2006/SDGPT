import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# -----------------------------
# Config
# -----------------------------
MODEL_NAME   = "microsoft/phi-2"
ADAPTER_PATH = "../model"

# -----------------------------
# 4-bit Quantization
# -----------------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

# -----------------------------
# Load Base Model + LoRA Adapter
# -----------------------------
print("🔄 Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

print("🔗 Attaching LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

# -----------------------------
# Load Tokenizer
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
)
tokenizer.pad_token = tokenizer.eos_token

# -----------------------------
# Inference Function
# -----------------------------
def ask_sdgpt(question: str) -> str:
    prompt = f"""### Instruction:
{question}

### Response:
1."""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        return_attention_mask=True,
    ).to("cuda")

    with torch.no_grad():
        output = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=400,
            do_sample=True,
            temperature=0.3,
            top_p=0.85,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output[0][inputs["input_ids"].shape[-1]:]
    return "1." + tokenizer.decode(new_tokens, skip_special_tokens=True)


# -----------------------------
# Interactive Chat Loop
# -----------------------------
print("\n" + "="*60)
print("  🤖 SDGPT — System Design Assistant")
print("  Type your system design question below.")
print("  Commands:  'exit' or 'quit' to stop")
print("="*60 + "\n")

while True:
    # Wait for user input
    try:
        user_input = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n👋 Goodbye!")
        break

    # Skip empty input
    if not user_input:
        print("⚠️  Please enter a question.\n")
        continue

    # Exit commands
    if user_input.lower() in {"exit", "quit", "q", "bye"}:
        print("👋 Goodbye!")
        break

    # Generate response
    print("\n🤖 SDGPT:\n")
    response = ask_sdgpt(user_input)
    print(response)
    print("\n" + "-"*60 + "\n")