import os
import sys
from PIL import Image


def remove_blue_channel(root_folder):
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')

    if not os.path.isdir(root_folder):
        print(f"Error: folder '{root_folder}' was not found.")
        return

    for dirpath, _, filenames in os.walk(root_folder):
        for filename in filenames:
            file_path = os.path.join(dirpath, filename)
            if not filename.lower().endswith(image_extensions):
                continue

            try:
                with Image.open(file_path) as img:
                    if img.mode == 'RGBA':
                        r, g, b, a = img.split()
                        zero_b = Image.new('L', img.size, 0)
                        new_img = Image.merge('RGBA', (r, g, zero_b, a))
                    elif img.mode == 'RGB':
                        r, g, b = img.split()
                        zero_b = Image.new('L', img.size, 0)
                        new_img = Image.merge('RGB', (r, g, zero_b))
                    else:
                        img = img.convert('RGB')
                        r, g, b = img.split()
                        zero_b = Image.new('L', img.size, 0)
                        new_img = Image.merge('RGB', (r, g, zero_b))

                    new_img.save(file_path)
                    print(f"{file_path} - blue channel removed")

            except Exception as e:
                print(f"Error while processing {file_path}: {e}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        folder = sys.argv[1]
    else:
        folder = input("Enter the folder path: ").strip()

    remove_blue_channel(folder)
