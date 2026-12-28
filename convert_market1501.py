import os
import shutil
from tqdm import tqdm

def convert_split(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)

    copied = 0
    skipped = 0

    for fname in tqdm(os.listdir(src_dir), desc=f"Processing {os.path.basename(src_dir)}"):
        if not fname.lower().endswith(".jpg"):
            continue

        pid = fname.split("_")[0]

        # Skip junk images
        if pid == "-1":
            skipped += 1
            continue

        pid_dir = os.path.join(dst_dir, pid)
        os.makedirs(pid_dir, exist_ok=True)

        src_path = os.path.join(src_dir, fname)
        dst_path = os.path.join(pid_dir, fname)

        if not os.path.exists(dst_path):
            shutil.copy2(src_path, dst_path)
            copied += 1

    print(f"✅ {os.path.basename(src_dir)} done | copied={copied}, skipped={skipped}\n")



BASE = r"E:\re-id\reid_project\datasets\market1501"

convert_split(
    src_dir=os.path.join(BASE, "bounding_box_train"),
    dst_dir=os.path.join(BASE, "train")
)

convert_split(
    src_dir=os.path.join(BASE, "query"),
    dst_dir=os.path.join(BASE, "query_reid")
)

convert_split(
    src_dir=os.path.join(BASE, "bounding_box_test"),
    dst_dir=os.path.join(BASE, "gallery")
)
