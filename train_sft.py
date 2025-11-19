# train_sft.py

import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType

# --------------------
# Config
# --------------------
MODEL_NAME = "microsoft/phi-2"          # HF model id
DATA_PATH = "data/seed_pairs.jsonl"     # your JSONL file
OUTPUT_DIR = "outputs/sft"              # where to save LoRA model

MAX_LENGTH = 512                        # max tokens per example
BATCH_SIZE = 1                          # keep tiny for M2
NUM_EPOCHS = 3
LR = 5e-5

# --------------------
# Device (MPS on Mac)
# --------------------
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


def format_example(example):
    """
    Build the final input text for SFT.
    Simple format: instruction style.
    """
    prompt = example["prompt"].strip()
    response = example["response"].strip()

    # System-style prefix to reinforce behavior
    system_prefix = (
        "You are an honest, concise, machine-like assistant. "
        "Answer in the minimum words needed. "
        "If you don't know, say so directly.\n\n"
    )

    full_input = f"{system_prefix}User: {prompt}\nAssistant:"
    example["input_text"] = full_input
    example["target_text"] = response
    return example


def tokenize_function(example, tokenizer):
    # Build one concatenated sequence: input + response + EOS
    text = example["input_text"] + " " + example["target_text"] + tokenizer.eos_token

    tokens = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
    )
    # Labels = same as input_ids (typical causal LM SFT)
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens


def main():
    # --------------------
    # Load dataset
    # --------------------
    ds = load_dataset("json", data_files=DATA_PATH)
    train_ds = ds["train"].map(format_example)

    # --------------------
    # Tokenizer
    # --------------------
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenized_train = train_ds.map(
        lambda ex: tokenize_function(ex, tokenizer),
        batched=True,
        remove_columns=train_ds.column_names,
    )

    # --------------------
    # Base model
    # --------------------
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map={"": device.type},   # send everything to mps or cpu
    )

    # --------------------
    # LoRA config
    # --------------------
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # common for transformer blocks
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # --------------------
    # Training args
    # --------------------
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=4,   # simulate bigger batch
        learning_rate=LR,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        bf16=False,                      # MPS uses float16 internally
        fp16=False,
        optim="adamw_torch",
        report_to="none",
    )

    # --------------------
    # Trainer
    # --------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
    )

    trainer.train()

    # Save the LoRA adapter
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved fine-tuned model to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

