from ultralytics import YOLO
import cv2
import pytesseract
import os
import pandas as pd
from PIL import Image

# load yolo model - uses pretrained yolov8n weights
model = YOLO("yolov8n.pt")

# incident-relevant classes from COCO dataset
RELEVANT_CLASSES = {
    0: "person",
    2: "car",
    5: "bus",
    7: "truck",
    15: "cat",   # sometimes animals in incidents
    16: "dog",
    56: "chair",
    58: "potted plant",
    # fire/smoke not in standard COCO, need custom model for that
}

# scene classification based on detected objects
def classify_scene(detected_labels):
    labels_lower = [l.lower() for l in detected_labels]
    if "fire" in labels_lower or "smoke" in labels_lower:
        return "Fire Scene"
    elif "car" in labels_lower or "truck" in labels_lower or "bus" in labels_lower:
        return "Vehicle Incident"
    elif "person" in labels_lower:
        return "Public Disturbance / Person Involved"
    else:
        return "General Incident"


def extract_text_from_image(img_path):
    # use tesseract to get any text in image (license plates, signs etc)
    try:
        img = Image.open(img_path)
        text = pytesseract.image_to_string(img)
        # clean it up
        text = " ".join(text.split())
        return text if len(text) > 3 else "None"
    except:
        return "None"


def run_detection(img_path):
    results = model(img_path, verbose=False)
    detections = results[0]

    labels = []
    boxes_count = 0
    confidences = []

    for box in detections.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]
        labels.append(label)
        confidences.append(conf)
        boxes_count += 1

    avg_conf = round(sum(confidences) / len(confidences), 2) if confidences else 0.0
    return labels, boxes_count, avg_conf


def process_image_folder(img_dir, output_csv="outputs/image_output.csv"):
    results = []
    valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
    img_files = [f for f in os.listdir(img_dir) if f.lower().endswith(valid_ext)]

    if not img_files:
        print("no images found in", img_dir)
        return

    for i, fname in enumerate(img_files):
        fpath = os.path.join(img_dir, fname)
        img_id = f"IMG_{str(i+1).zfill(3)}"
        print(f"processing {fname}...")

        try:
            labels, box_count, avg_conf = run_detection(fpath)
            scene = classify_scene(labels)
            extracted_text = extract_text_from_image(fpath)

            results.append({
                "Image_ID": img_id,
                "Filename": fname,
                "Scene_Type": scene,
                "Objects_Detected": ", ".join(set(labels)) if labels else "None",
                "Object_Count": box_count,
                "Text_Extracted": extracted_text,
                "Confidence_Score": avg_conf
            })

        except Exception as e:
            print(f"error on {fname}: {e}")
            continue

    df = pd.DataFrame(results)
    os.makedirs("outputs", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"saved to {output_csv}")
    print(df)
    return df


if __name__ == "__main__":
    process_image_folder("data/images")
