# import os 
# import shutil
# from sklearn.model_selection  import train_test_split
# from collections import Counter
# #paths 
# img_folder=r"C:\Users\sweet\Downloads\archive (11)\images"
# label_folder=r"C:\Users\sweet\Downloads\archive (11)\labels"
# output_folder="dataset_formated"

# classes =['good', 'hole', 'objects', 'oil spot']
# #folder structure
# for split in['train','test']:
#     for cat in ['good', 'hole', 'objects', 'oil spot']:
#         os.makedirs(os.path.join(output_folder,split,cat),exist_ok=True)

# img_files = os.listdir(img_folder)

# X=[]
# y=[]

# for img_file in img_files:
#     label_file = img_file.replace('.tif','.txt')
#     label_path = os.path.join(label_folder,label_file)


#     if  os.path.exists(label_path):
#         with open(label_path,'r') as f:
#             first_line =f.readline().strip()
#             class_id =int(first_line.split()[0])
#             label_name =classes[class_id]

#             X.append(img_file)
#             y.append(label_name)
# #split 
# x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
# #copy trian imgs
# for img,label in zip(x_train,y_train):
#     shutil.copy(
#         os.path.join(img_folder,img),
#         os.path.join(output_folder,'train',label,img)
#     )

# #copy tets imgs
# for img,label in zip(x_test,y_test):
#     shutil.copy(
#         os.path.join(img_folder,img),
#         os.path.join(output_folder,"test",label,img)
#     )

# print(Counter(y_train))
# print(Counter(y_test))
# print("dataset formated")

import os
import shutil
import random
from pathlib import Path

# ====== CONFIG ======
SOURCE_DIR = r"C:\Users\sweet\Downloads\archive (12)"          # your current dataset folder
DEST_DIR = "dataset_split"      # new split folder

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)
# =====================

classes = os.listdir(SOURCE_DIR)

# Create folder structure
for split in ["train", "val", "test"]:
    for cls in classes:
        os.makedirs(os.path.join(DEST_DIR, split, cls), exist_ok=True)

print("Creating splits...\n")

for cls in classes:
    cls_path = os.path.join(SOURCE_DIR, cls)
    images = os.listdir(cls_path)

    random.shuffle(images)

    total = len(images)
    train_end = int(total * TRAIN_RATIO)
    val_end = int(total * (TRAIN_RATIO + VAL_RATIO))

    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]

    for img in train_imgs:
        shutil.copy(
            os.path.join(cls_path, img),
            os.path.join(DEST_DIR, "train", cls, img)
        )

    for img in val_imgs:
        shutil.copy(
            os.path.join(cls_path, img),
            os.path.join(DEST_DIR, "val", cls, img)
        )

    for img in test_imgs:
        shutil.copy(
            os.path.join(cls_path, img),
            os.path.join(DEST_DIR, "test", cls, img)
        )

    print(f"{cls}:")
    print(f"  Train: {len(train_imgs)}")
    print(f"  Val:   {len(val_imgs)}")
    print(f"  Test:  {len(test_imgs)}\n")
    

print("Dataset split completed successfully.")
