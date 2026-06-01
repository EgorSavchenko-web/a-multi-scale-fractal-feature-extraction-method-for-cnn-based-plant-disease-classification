import os
import random
import sys
from PIL import Image, ImageDraw


def add_random_lines(root_folder, coverage=0.1, line_width=5):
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

                    iteration = 0
                    while covered_area < target_area:
                        x1, y1 = random.randint(0, width), random.randint(0, height)
                        x2, y2 = random.randint(0, width), random.randint(0, height)
                        draw.line((x1, y1, x2, y2), fill=(0, 0, 0), width=line_width)
                        line_length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
                        covered_area += line_length * line_width
                        iteration += 1

                    img.save(file_path)
                    print(f"{file_path}: {iteration} lines (~{coverage * 100:.0f}%)")

            except Exception as e:
                print(f"Error while processing {file_path}: {e}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        folder = sys.argv[1]
    else:
        folder = input("Enter the folder path: ").strip()

    add_random_lines(folder, coverage=0.1, line_width=5)
