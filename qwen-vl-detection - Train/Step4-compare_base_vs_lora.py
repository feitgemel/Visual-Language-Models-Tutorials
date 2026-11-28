# ==============================================================================
# STEP 1: Environment Setup & Imports
# ==============================================================================
import os
import re
import glob
import json
import random

import cv2
import numpy as np
import torch
import supervision as sv
import matplotlib.pyplot as plt
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
from qwen_vl_utils import process_vision_info


# ==============================================================================
# STEP 2: Load Base Model & Trained LoRA Adapter Weights (Single Model in VRAM)
# ==============================================================================
BASE_MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
LORA_DIR = "results/qwen3-vl-2b-nutrition-lora-model-weights"

### Load the processor saved during training (keeps the same resolution settings).
processor = AutoProcessor.from_pretrained(LORA_DIR)

### Load the base model once in bfloat16 and attach your trained LoRA weights.
### We will use `model.disable_adapter()` to run the untouched base model
### without loading a second copy into VRAM.
base_model = AutoModelForImageTextToText.from_pretrained(
    BASE_MODEL_ID,
    dtype=torch.bfloat16,
    device_map="auto"
)
model = PeftModel.from_pretrained(base_model, LORA_DIR)
model.eval()


# ==============================================================================
# STEP 3: Pick a Random Validation Image & Set Exact Training Prompt
# ==============================================================================
VAL_IMAGES_DIR = "/mnt/d/Data-Sets-Object-Detection/nutrition_qwen_dataset/images/val"
all_val_images = glob.glob(os.path.join(VAL_IMAGES_DIR, "*.jpg"))

if not all_val_images:
    raise FileNotFoundError(f"No .jpg images found in {VAL_IMAGES_DIR}")

IMAGE_PATH = random.choice(all_val_images)
image_filename = os.path.basename(IMAGE_PATH)
os.makedirs("results", exist_ok=True)
OUTPUT_COMPARE_PATH = os.path.join("results", f"compare_{image_filename}")

print(f"Selected random image: {IMAGE_PATH}")

### Must match the exact prompt used in Step1-prepare_dataset.py:
PROMPT = (
    "Locate every nutrition-table, nutrition-table-small, "
    "nutrition-table-small-energy, and nutrition-table-text in the image "
    "and output their coordinates in JSON format with 'bbox_2d' and 'label'."
)

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": IMAGE_PATH},
            {"type": "text", "text": PROMPT},
        ],
    }
]


# ==============================================================================
# STEP 4: Run Inference on BOTH Base Model & Fine-Tuned LoRA Model
# ==============================================================================
text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
image_inputs, _ = process_vision_info(messages)

inputs = processor(
    text=[text],
    images=image_inputs,
    padding=True,
    return_tensors="pt",
).to(model.device)


def run_generation(model_obj, model_inputs) -> str:
    with torch.no_grad():
        generated_ids = model_obj.generate(
            **model_inputs,
            max_new_tokens=512,
            do_sample=False
        )

    ### Trim prompt tokens and decode only the model's response.
    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True
    )[0]


### 1) Initial Base Model (LoRA adapters temporarily disabled)
with model.disable_adapter():
    base_raw_response = run_generation(model, inputs)

### 2) Fine-Tuned Model (LoRA adapters active)
lora_raw_response = run_generation(model, inputs)

print("\n" + "=" * 60)
print("BASE MODEL (Qwen3-VL-2B-Instruct) RAW OUTPUT:")
print("=" * 60)
print(base_raw_response)

print("\n" + "=" * 60)
print("FINE-TUNED MODEL (Base + LoRA) RAW OUTPUT:")
print("=" * 60)
print(lora_raw_response)


# ==============================================================================
# STEP 5: Parse JSON Coordinates, Annotate & Display Side-by-Side Comparison
# ==============================================================================
def parse_qwen_detections(response_text: str, img_width: int, img_height: int) -> sv.Detections:
    ### Extract the JSON array from markdown code fences or raw text.
    match = re.search(r"\[.*\]", response_text, re.DOTALL)
    if not match:
        return sv.Detections.empty()

    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return sv.Detections.empty()

    if not isinstance(items, list) or not items:
        return sv.Detections.empty()

    xyxy_list = []
    class_names = []

    for item in items:
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox_2d")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue

        x1_norm, y1_norm, x2_norm, y2_norm = bbox

        ### Convert normalized [0..1000] coordinates back to image pixel coordinates.
        x1 = (float(x1_norm) / 1000.0) * img_width
        y1 = (float(y1_norm) / 1000.0) * img_height
        x2 = (float(x2_norm) / 1000.0) * img_width
        y2 = (float(y2_norm) / 1000.0) * img_height

        xyxy_list.append([x1, y1, x2, y2])
        class_names.append(str(item.get("label", "unknown")))

    if not xyxy_list:
        return sv.Detections.empty()

    unique_classes = sorted(set(class_names))
    class_ids = np.array([unique_classes.index(name) for name in class_names])

    return sv.Detections(
        xyxy=np.array(xyxy_list, dtype=np.float32),
        class_id=class_ids,
        data={"class_name": np.array(class_names)}
    )


def annotate_image(image_bgr: np.ndarray, detections: sv.Detections, hex_color: str) -> np.ndarray:
    h, w, _ = image_bgr.shape
    dynamic_thickness = max(4, int(max(h, w) / 250))
    dynamic_text_scale = max(1.0, max(h, w) / 1000.0)
    dynamic_text_thickness = max(2, int(dynamic_thickness / 2))

    box_annotator = sv.BoxAnnotator(
        color=sv.Color.from_hex(hex_color),
        thickness=dynamic_thickness
    )
    label_annotator = sv.LabelAnnotator(
        color=sv.Color.from_hex(hex_color),
        text_color=sv.Color.BLACK,
        text_scale=dynamic_text_scale,
        text_thickness=dynamic_text_thickness,
        text_padding=10
    )

    annotated = box_annotator.annotate(scene=image_bgr.copy(), detections=detections)
    annotated = label_annotator.annotate(
        scene=annotated,
        detections=detections,
        labels=detections.data.get("class_name", [])
    )
    return annotated


image_bgr = cv2.imread(IMAGE_PATH)
h, w, _ = image_bgr.shape

base_detections = parse_qwen_detections(base_raw_response, w, h)
lora_detections = parse_qwen_detections(lora_raw_response, w, h)

base_annotated_rgb = cv2.cvtColor(
    annotate_image(image_bgr, base_detections, "#FF9900"), cv2.COLOR_BGR2RGB
)
lora_annotated_rgb = cv2.cvtColor(
    annotate_image(image_bgr, lora_detections, "#00FF00"), cv2.COLOR_BGR2RGB
)

fig, axes = plt.subplots(1, 2, figsize=(18, 10))

axes[0].imshow(base_annotated_rgb)
axes[0].axis("off")
axes[0].set_title(
    f"Base Qwen3-VL-2B-Instruct | Detections: {len(base_detections)}",
    fontsize=14
)

axes[1].imshow(lora_annotated_rgb)
axes[1].axis("off")
axes[1].set_title(
    f"Fine-Tuned (LoRA) | Detections: {len(lora_detections)}",
    fontsize=14
)

fig.suptitle(image_filename, fontsize=16)
plt.tight_layout()
plt.savefig(OUTPUT_COMPARE_PATH, dpi=150, bbox_inches="tight")
print(f"\nSide-by-side comparison saved to: {OUTPUT_COMPARE_PATH}")
plt.show()
