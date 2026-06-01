import os
import random
import shutil
import sys
from pathlib import Path

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.JPG', '.JPEG', '.PNG'}

def is_image_file(filename):
    return Path(filename).suffix in IMAGE_EXTENSIONS

def collect_images(class_folder):
    all_files = os.listdir(class_folder)
    images = [f for f in all_files if is_image_file(f)]
    return [os.path.join(class_folder, img) for img in images]

def copy_random_images(src_class_path, dst_class_path, n):
    images = collect_images(src_class_path)
    if not images:
        print(f"Warning: no images in folder {src_class_path}, skipping.")
        return

    selected = random.sample(images, min(n, len(images)))
    if len(images) < n:
        print(f"Warning: {src_class_path} has only {len(images)} images, {n} required. Copied {len(images)}.")

    os.makedirs(dst_class_path, exist_ok=True)

    for img_path in selected:
        shutil.copy2(img_path, dst_class_path)

def process_dataset(src_root, dst_root, num_images):
    class_names = {'bacteria', 'fungi', 'healthy', 'parasites', 'viruses'}

    for current_dir, subdirs, files in os.walk(src_root):
        dir_name = os.path.basename(current_dir)
        if dir_name in class_names:
            rel_path = os.path.relpath(current_dir, src_root)
            dst_class_path = os.path.join(dst_root, rel_path)
            copy_random_images(current_dir, dst_class_path, num_images)

def main():
    if len(sys.argv) > 1:
        src_root = sys.argv[1]
    else:
        src_root = "CNN_dataset_root"

    if not os.path.isdir(src_root):
        print(f"Error: folder '{src_root}' not found.")
        return

    copies = [("_5", 5), ("_10", 10), ("_20", 20), ("_50", 50)]

    for suffix, n in copies:
        dst_root = src_root.rstrip('/\\') + suffix
        if os.path.exists(dst_root):
            print(f"Removing existing folder: {dst_root}")
            shutil.rmtree(dst_root)
        print(f"Creating copy with {n} photos: {dst_root}")
        process_dataset(src_root, dst_root, n)
        print(f"Done: {dst_root}")

if __name__ == "__main__":
    main()
