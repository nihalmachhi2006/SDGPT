import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model

# -----------------------------
# Config
# -----------------------------
MODEL_NAME = "microsoft/phi-2"
DATA_PATH  = "../data/train.jsonl"
OUTPUT_DIR = "../model"
MAX_LENGTH = 768

# -----------------------------
# Load Tokenizer
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# -----------------------------
# 4-bit Quantization
# -----------------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,     # ✅ saves extra memory
)

# -----------------------------
# Load Base Model
# -----------------------------
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
model.config.pad_token_id = tokenizer.eos_token_id
model.config.use_cache = False          # ✅ required for gradient checkpointing

# -----------------------------
# LoRA Config — bigger rank, more layers
# -----------------------------
lora_config = LoraConfig(
    r=32,                               # ✅ increased from 16
    lora_alpha=64,                      # ✅ increased from 32
    target_modules=[
        "q_proj",
        "v_proj",
        "k_proj",                       # ✅ added
        "dense",                        # ✅ added (phi-2 MLP layer)
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# -----------------------------
# Load Dataset
# -----------------------------
dataset = load_dataset("json", data_files=DATA_PATH)
print(f"✅ Loaded {len(dataset['train'])} training samples")

# -----------------------------
# Format & Tokenize
# -----------------------------
def format_example(example):
    # Full prompt with instruction and response
    prompt = f"""### Instruction:
{example['instruction']}

### Response:
{example['response']}"""

    tokens = tokenizer(
        prompt,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )

    # ✅ Mask padding tokens in labels so loss ignores them
    labels = tokens["input_ids"].copy()
    labels = [
        token if token != tokenizer.pad_token_id else -100
        for token in labels
    ]
    tokens["labels"] = labels
    return tokens

tokenized_dataset = dataset["train"].map(
    format_example,
    remove_columns=dataset["train"].column_names,
)

# -----------------------------
# Training Arguments
# -----------------------------
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,      # ✅ effective batch = 8
    num_train_epochs=10,                # ✅ more epochs for small dataset
    logging_steps=5,                    # ✅ log more frequently
    save_strategy="epoch",
    learning_rate=2e-4,
    fp16=True,
    optim="paged_adamw_32bit",
    lr_scheduler_type="cosine",         # ✅ better convergence
    warmup_ratio=0.05,                  # ✅ warmup for stability
    report_to="none",
    gradient_checkpointing=True,        # ✅ saves GPU memory
    dataloader_pin_memory=False,
)

# -----------------------------
# Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# -----------------------------
# Train
# -----------------------------
print("🚀 Starting training...")
trainer.train()

# -----------------------------
# Save LoRA Adapter + Tokenizer
# -----------------------------
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"✅ Training Complete — model saved to {OUTPUT_DIR}")
print("\n📊 Final loss should be below 0.3 for good results.")
print("▶  Next: cd ../inference && python inference_lora.py")