# Link to the dataset : https://huggingface.co/datasets/openfoodfacts/nutrition-table-detection


# ==============================================================================
# STEP 1: Environment Setup & Imports
# ==============================================================================
import os
import json
from datasets import load_dataset


# ==============================================================================
# STEP 2: Define Dataset Source, Output Directories & Detection Prompt
# ==============================================================================
### Official Hugging Face Hub repository ID to download the dataset from:
DATASET_NAME = "openfoodfacts/nutrition-table-detection"

### Save processed images and JSONL files to D: drive (using WSL mount path):
BASE_DIR = "/mnt/d/Data-Sets-Object-Detection/nutrition_qwen_dataset"
IMAGES_DIR = os.path.join(BASE_DIR, "images")

os.makedirs(os.path.join(IMAGES_DIR, "train"), exist_ok=True)
os.makedirs(os.path.join(IMAGES_DIR, "val"), exist_ok=True)

### Keep the prompt identical to what you will use later during inference.
PROMPT = (
    "Locate every nutrition-table, nutrition-table-small, "
    "nutrition-table-small-energy, and nutrition-table-text in the image "
    "and output their coordinates in JSON format with 'bbox_2d' and 'label'."
)


# ==============================================================================
# STEP 3: Download Raw Dataset from Hugging Face Hub
# ==============================================================================
print(f"Downloading dataset: {DATASET_NAME} ...")
raw_dataset = load_dataset(DATASET_NAME)


# ==============================================================================
# STEP 4: Convert Bounding Boxes & Save Images + JSONL Annotations
# ==============================================================================
def process_and_save_split(split_name: str):
    split_data = raw_dataset[split_name]
    jsonl_path = os.path.join(BASE_DIR, f"{split_name}.jsonl")
    split_img_dir = os.path.join(IMAGES_DIR, split_name)

    saved_count = 0

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for idx, example in enumerate(split_data):
            ### 1. Save PIL image locally as RGB JPEG to save RAM during training.
            img_filename = f"{split_name}_{idx:05d}.jpg"
            img_path = os.path.join(split_img_dir, img_filename)
            
            image = example["image"].convert("RGB")
            image.save(img_path, format="JPEG", quality=95)

            ### 2. Convert coordinates from (y_min, x_min, y_max, x_max) [0..1]
            ###    to Qwen3-VL format [x_min, y_min, x_max, y_max] [0..1000].
            bboxes = example["objects"]["bbox"]
            categories = example["objects"]["category_name"]
            annotations_list = []

            for bbox, label in zip(bboxes, categories):
                y_min, x_min, y_max, x_max = bbox

                x1 = max(0, min(1000, int(round(x_min * 1000))))
                y1 = max(0, min(1000, int(round(y_min * 1000))))
                x2 = max(0, min(1000, int(round(x_max * 1000))))
                y2 = max(0, min(1000, int(round(y_max * 1000))))

                annotations_list.append({
                    "bbox_2d": [x1, y1, x2, y2],
                    "label": label
                })

            ### 3. Build Qwen conversational sample pointing to the saved image path.
            sample = {
                "image_path": img_path,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img_path},
                            {"type": "text", "text": PROMPT},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": f"```json\n{json.dumps(annotations_list)}\n```"
                            }
                        ],
                    },
                ],
            }

            f.write(json.dumps(sample) + "\n")
            saved_count += 1

    print(f"[{split_name.upper()}] Saved {saved_count} images and annotations to {jsonl_path}")


# ==============================================================================
# STEP 5: Run Conversion for Train and Validation Splits
# ==============================================================================
if __name__ == "__main__":
    process_and_save_split("train")
    process_and_save_split("val")
    print("Dataset preparation complete!")