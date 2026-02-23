import os
import random
import shutil

GOOD_PATH = "dataset_split/train/good"
TARGET_COUNT = 1000

images = os.listdir(GOOD_PATH)

if len(images) > TARGET_COUNT:
    random.shuffle(images)
    images_to_remove = images[TARGET_COUNT:]

    for img in images_to_remove:
        os.remove(os.path.join(GOOD_PATH, img))

print("Good class reduced to 1000 images.")
count = len(os.listdir(GOOD_PATH))
print("Number of GOOD training images:", count)
