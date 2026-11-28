# ==============================================================================
# STEP 1: Environment Setup & Suppressing Warnings
# ==============================================================================
import os
import json
import warnings

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer
from qwen_vl_utils import process_vision_info


# ==============================================================================
# STEP 2: Load Prepared Local JSONL Datasets from D: Drive
# ==============================================================================
DATASET_DIR = "/mnt/d/Data-Sets-Object-Detection/nutrition_qwen_dataset"

def load_jsonl_dataset(jsonl_path: str) -> list[dict]:
    ### Read each line from the JSONL file into a list of conversation samples.
    samples = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples

train_dataset = load_jsonl_dataset(os.path.join(DATASET_DIR, "train.jsonl"))
val_dataset = load_jsonl_dataset(os.path.join(DATASET_DIR, "val.jsonl"))

print(f"Loaded {len(train_dataset)} train samples and {len(val_dataset)} val samples.")


# ==============================================================================
# STEP 3: Load Base Model, Processor & Configure LoRA for 8GB VRAM
# ==============================================================================
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
OUTPUT_DIR = "results/qwen3-vl-2b-nutrition-lora-model-weights"

### Use moderate image resolution during training so activations fit in 8GB VRAM.
MIN_PIXELS = 256 * 32 * 32
MAX_PIXELS = 640 * 32 * 32

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}
)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map="auto"
)

### Attach lightweight LoRA adapters to attention and MLP projection layers.
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()


# ==============================================================================
# STEP 4: Build Multimodal Data Collator (On-the-Fly Image Loading)
# ==============================================================================
def collate_fn(examples):
    ### Format chat templates for each sample in the batch.
    texts = [
        processor.apply_chat_template(ex["messages"], tokenize=False)
        for ex in examples
    ]
    
    ### Load and resize images from the local JPEG paths on the fly.
    image_inputs = [process_vision_info(ex["messages"])[0] for ex in examples]

    batch = processor(
        text=texts,
        images=image_inputs,
        padding=True,
        return_tensors="pt",
    )

    ### Mask padding and image tokens so loss is computed only on assistant JSON.
    labels = batch["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100

    image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    labels[labels == image_token_id] = -100

    batch["labels"] = labels
    return batch



# ==============================================================================
# STEP 5: Configure Training Hyperparameters & Start Fine-Tuning
# ==============================================================================
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=2,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    warmup_steps=15,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    bf16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    remove_unused_columns=False,
    dataset_kwargs={"skip_prepare_dataset": True},
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=collate_fn,
    processing_class=processor.tokenizer,
)

### Run training and save the final LoRA adapter weights and processor.
trainer.train()
trainer.save_model(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)
print(f"Fine-tuning complete! LoRA adapter saved to: {OUTPUT_DIR}")