# ==============================================================================
# STEP 1: Environment Setup & Imports
# ==============================================================================
import os
import re
import glob
import json
import random
import warnings


import cv2
import numpy as np
import torch
import supervision as sv
import matplotlib.pyplot as plt
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
from qwen_vl_utils import process_vision_info


# ==============================================================================
# STEP 2: Load Base Model & Trained LoRA Adapter Weights
# ==============================================================================
BASE_MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
LORA_DIR = "results/qwen3-vl-2b-nutrition-lora-model-weights"

### Load the processor saved during training (keeps the same resolution settings).
processor = AutoProcessor.from_pretrained(LORA_DIR)

### Load the base model in bfloat16 and attach your trained LoRA weights.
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
OUTPUT_IMAGE_PATH = os.path.join("results", f"pred_{image_filename}")

print(f"Selected random image: {IMAGE_PATH}")

### Must match the exact prompt used in Step2a-prepare_dataset.py:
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
# STEP 4: Run Inference with the Fine-Tuned Model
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

with torch.no_grad():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False
    )

### Trim prompt tokens and decode only the model's JSON response.
generated_ids_trimmed = [
    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
raw_response = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True
)[0]

print("Model Raw Output:\n", raw_response)


# ==============================================================================
# STEP 5: Parse JSON Coordinates, Annotate Dynamically & Display with Matplotlib
# ==============================================================================
def parse_qwen_detections(response_text: str, img_width: int, img_height: int) -> sv.Detections:
    ### Extract the JSON array from markdown code fences or raw text.
    match = re.search(r"\[.*\]", response_text, re.DOTALL)
    if not match:
        return sv.Detections.empty()

    items = json.loads(match.group(0))
    if not items:
        return sv.Detections.empty()

    xyxy_list = []
    class_names = []

    for item in items:
        x1_norm, y1_norm, x2_norm, y2_norm = item["bbox_2d"]

        ### Convert normalized [0..1000] coordinates back to image pixel coordinates.
        x1 = (x1_norm / 1000.0) * img_width
        y1 = (y1_norm / 1000.0) * img_height
        x2 = (x2_norm / 1000.0) * img_width
        y2 = (y2_norm / 1000.0) * img_height

        xyxy_list.append([x1, y1, x2, y2])
        class_names.append(item["label"])

    unique_classes = sorted(set(class_names))
    class_ids = np.array([unique_classes.index(name) for name in class_names])

    return sv.Detections(
        xyxy=np.array(xyxy_list, dtype=np.float32),
        class_id=class_ids,
        data={"class_name": np.array(class_names)}
    )

### Load original image and compute dynamic thickness/text scale for high-res images.
image_bgr = cv2.imread(IMAGE_PATH)
h, w, _ = image_bgr.shape

detections = parse_qwen_detections(raw_response, w, h)

dynamic_thickness = max(4, int(max(h, w) / 250))
dynamic_text_scale = max(1.0, max(h, w) / 1000.0)
dynamic_text_thickness = max(2, int(dynamic_thickness / 2))

box_annotator = sv.BoxAnnotator(
    color=sv.Color.from_hex("#00FF00"),
    thickness=dynamic_thickness
)
label_annotator = sv.LabelAnnotator(
    color=sv.Color.from_hex("#00FF00"),
    text_color=sv.Color.BLACK,
    text_scale=dynamic_text_scale,
    text_thickness=dynamic_text_thickness,
    text_padding=10
)

annotated_bgr = box_annotator.annotate(scene=image_bgr.copy(), detections=detections)
annotated_bgr = label_annotator.annotate(
    scene=annotated_bgr,
    detections=detections,
    labels=detections.data.get("class_name", [])
)

cv2.imwrite(OUTPUT_IMAGE_PATH, annotated_bgr)
print(f"Annotated image saved to: {OUTPUT_IMAGE_PATH}")

### Convert BGR to RGB and display the result using Matplotlib.
annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(10, 12))
plt.imshow(annotated_rgb)
plt.axis("off")
plt.title(f"{image_filename} | Detections: {len(detections)}", fontsize=14)
plt.tight_layout()
plt.show()