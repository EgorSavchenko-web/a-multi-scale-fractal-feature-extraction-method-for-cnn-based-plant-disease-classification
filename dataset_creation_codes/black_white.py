import os
import sys
from PIL import Image

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')


def convert_to_grayscale(file_path):
    try:
        with Image.open(file_path) as img:
            grayscale = img.convert('L')
            grayscale.save(file_path)
        print(f"Processed: {file_path}")
    except Exception as e:
        print(f"Error while processing {file_path}: {e}")


def process_folder(root_folder):
    if not os.path.isdir(root_folder):
        print(f"Error: folder '{root_folder}' does not exist or is not a directory.")
        return

    for dirpath, _, filenames in os.walk(root_folder):
        for filename in filenames:
            if filename.lower().endswith(IMAGE_EXTENSIONS):
                file_path = os.path.join(dirpath, filename)
                convert_to_grayscale(file_path)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        folder_path = sys.argv[1]
    else:
        folder_path = input("Enter the folder path: ").strip()

    process_folder(folder_path)
    print("Done!")
