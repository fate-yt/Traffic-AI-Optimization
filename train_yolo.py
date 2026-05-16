# 2_train_yolo.py
# Trains YOLOv8n on the parking dataset.
# After training, runs prediction on test set and saves results.

import os
from ultralytics import YOLO
import pandas as pd

BASE      = os.path.dirname(os.path.abspath(__file__))
YAML_PATH = os.path.join(BASE, 'data.yaml')
TEST_IMG  = os.path.join(BASE, 'parking_dataset', 'test', 'images')

# ── Step 1: Train ──────────────────────────────────────────────────────────
model = YOLO('yolov8n.pt')  # downloads ~6MB pretrained weights automatically

results = model.train(
    data    = YAML_PATH,
    epochs  = 10,          # increase to 100 for better accuracy
    imgsz   = 640,
    batch   = 8,           # lower to 4 if you get memory errors
    name    = 'parking_run',
    project = os.path.join(BASE, 'runs'),
    patience= 15,          # early stopping
    workers = 0,           # set to 0 on Windows to avoid multiprocessing errors
    verbose = True,
)

print("\nTraining complete.")
print(f"Best weights saved at: runs/parking_run/weights/best.pt")

# ── Step 2: Validate ────────────────────────────────────────────────────────
best_model = YOLO(os.path.join(BASE, 'runs', 'parking_run', 'weights', 'best.pt'))
val_results = best_model.val(data=YAML_PATH)
print(f"\nValidation mAP50: {val_results.box.map50:.4f}")
print(f"Validation mAP50-95: {val_results.box.map:.4f}")

# ── Step 3: Predict on test set and save CSV for File 3 ────────────────────
test_images = [os.path.join(TEST_IMG, f)
               for f in os.listdir(TEST_IMG)
               if f.endswith(('.jpg', '.jpeg', '.png'))]

rows = []
for img_path in test_images:
    preds = best_model(img_path, verbose=False)[0]
    boxes = preds.boxes

    legal_count   = 0
    illegal_count = 0

    if boxes is not None and len(boxes) > 0:
        for cls_id in boxes.cls.tolist():
            if int(cls_id) == 0:
                legal_count   += 1
            else:
                illegal_count += 1

    total        = legal_count + illegal_count
    density_cls  = 1 if illegal_count > 0 else 0  # 1 = illegal present

    rows.append({
        'image':          os.path.basename(img_path),
        'legal_count':    legal_count,
        'illegal_count':  illegal_count,
        'total_vehicles': total,
        'density_class':  density_cls,   # used by File 3
    })

df = pd.DataFrame(rows)
out_csv = os.path.join(BASE, 'test_predictions.csv')
df.to_csv(out_csv, index=False)
print(f"\nPredictions saved to: {out_csv}")
print(df.head(10))
print("\nNow run 3_extract_and_classify.py")