import os
import random
import sys
from PIL import Image, ImageDraw


def add_random_squares(root_folder, coverage=0.1, min_size=10, max_size=None):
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
                    if img.mode != 'RGB':
                        img = img.convert('RGB')

                    width, height = img.size
                    draw = ImageDraw.Draw(img)
                    total_area = width * height
                    target_area = total_area * coverage
                    covered_area = 0

                    if max_size is None:
                        local_max_size = max(min(width, height) // 10, min_size)
                    else:
                        local_max_size = max_size

                    iteration = 0
                    while covered_area < target_area:
                        size = random.randint(min_size, local_max_size)
                        x = random.randint(0, max(0, width - size))
                        y = random.randint(0, max(0, height - size))

                        draw.rectangle([x, y, x + size, y + size], fill=(0, 0, 0))
                        covered_area += size * size
                        iteration += 1

                    img.save(file_path)
                    print(f"{file_path}: drew {iteration} squares (~{coverage * 100:.0f}%)")

            except Exception as e:
                print(f"Error while processing {file_path}: {e}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        folder = sys.argv[1]
    else:
        folder = input("Enter the folder path: ").strip()

    add_random_squares(folder, coverage=0.1)
