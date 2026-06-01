import os
import sys
from PIL import Image


def make_semitransparent(root_folder, opacity=0.5):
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
                    img = img.convert('RGBA')
                    r, g, b, a = img.split()
                    a = a.point(lambda p: int(p * opacity))
                    new_img = Image.merge('RGBA', (r, g, b, a))

                    new_file_path = os.path.splitext(file_path)[0] + '.png'
                    new_img.save(new_file_path, 'PNG')

                    if new_file_path != file_path:
                        os.remove(file_path)

                    print(f"{file_path} -> {new_file_path} (opacity {opacity * 100:.0f}%)")

            except Exception as e:
                print(f"Error while processing {file_path}: {e}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        folder = sys.argv[1]
    else:
        folder = input("Enter the folder path: ").strip()

    make_semitransparent(folder, opacity=0.5)
