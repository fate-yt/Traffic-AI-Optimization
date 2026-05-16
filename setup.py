# 1_setup.py
# Run this ONCE before anything else.
# It splits train images into train / valid / test folders.

import os, shutil, random

random.seed(42)

BASE        = os.path.dirname(os.path.abspath(__file__))
SRC_IMAGES  = os.path.join(BASE, 'parking_dataset', 'train', 'images')
SRC_LABELS  = os.path.join(BASE, 'parking_dataset', 'train', 'labels')

TRAIN_IMG   = os.path.join(BASE, 'parking_dataset', 'train',  'images')
TRAIN_LBL   = os.path.join(BASE, 'parking_dataset', 'train',  'labels')
VALID_IMG   = os.path.join(BASE, 'parking_dataset', 'valid',  'images')
VALID_LBL   = os.path.join(BASE, 'parking_dataset', 'valid',  'labels')
TEST_IMG    = os.path.join(BASE, 'parking_dataset', 'test',   'images')
TEST_LBL    = os.path.join(BASE, 'parking_dataset', 'test',   'labels')

for d in [VALID_IMG, VALID_LBL, TEST_IMG, TEST_LBL]:
    os.makedirs(d, exist_ok=True)

# Collect all image filenames
all_images = [f for f in os.listdir(TRAIN_IMG)
              if f.endswith(('.jpg', '.jpeg', '.png'))]
random.shuffle(all_images)

n_total  = len(all_images)
n_valid  = int(n_total * 0.15)   # 15% validation
n_test   = int(n_total * 0.10)   # 10% test
n_train  = n_total - n_valid - n_test

valid_set = all_images[:n_valid]
test_set  = all_images[n_valid:n_valid + n_test]

print(f"Total images: {n_total}")
print(f"Train: {n_train}  |  Valid: {n_valid}  |  Test: {n_test}")

def move_split(file_list, src_img, src_lbl, dst_img, dst_lbl):
    for img_file in file_list:
        label_file = os.path.splitext(img_file)[0] + '.txt'
        shutil.move(os.path.join(src_img, img_file),
                    os.path.join(dst_img, img_file))
        lbl_path = os.path.join(src_lbl, label_file)
        if os.path.exists(lbl_path):
            shutil.move(lbl_path, os.path.join(dst_lbl, label_file))

move_split(valid_set, TRAIN_IMG, TRAIN_LBL, VALID_IMG, VALID_LBL)
move_split(test_set,  TRAIN_IMG, TRAIN_LBL, TEST_IMG,  TEST_LBL)

# Write corrected data.yaml
yaml_content = f"""train: {TRAIN_IMG}
val:   {VALID_IMG}
test:  {TEST_IMG}

nc: 2
names: ['Legalparking', 'illegalparking']
"""

yaml_path = os.path.join(BASE, 'data.yaml')
with open(yaml_path, 'w') as f:
    f.write(yaml_content)

print(f"\ndata.yaml written to: {yaml_path}")
print("Setup complete. Now run 2_train_yolo.py")