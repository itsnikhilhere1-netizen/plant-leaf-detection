import os
import shutil

SOURCE = r"C:\Users\91805\Downloads\archive"
DEST = "dataset"

for plant in os.listdir(SOURCE):
    plant_path = os.path.join(SOURCE, plant)
    if not os.path.isdir(plant_path):
        continue
    for split in ["train", "test"]:
        split_path = os.path.join(plant_path, split)
        if not os.path.isdir(split_path):
            continue
        for disease in os.listdir(split_path):
            disease_path = os.path.join(split_path, disease)
            if not os.path.isdir(disease_path):
                continue
            class_name = plant + "_" + disease
            target = os.path.join(DEST, split, class_name)
            os.makedirs(target, exist_ok=True)
            for img in os.listdir(disease_path):
                if not img.lower().endswith((".jpg",".jpeg",".png")):
                    continue
                shutil.copy(os.path.join(disease_path, img), os.path.join(target, img))
        print("Done:", plant, split)

print("All finished!")