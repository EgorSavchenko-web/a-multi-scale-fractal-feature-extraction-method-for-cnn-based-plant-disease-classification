import argparse
import os
import shutil
from pathlib import Path

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

def is_leaf_directory(path: Path) -> bool:
    try:
        return not any(p.is_dir() for p in path.iterdir())
    except PermissionError:
        return False

def clean_leaf_directories(root: Path, dry_run: bool = False):
    deleted_count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        if is_leaf_directory(current):
            print(f"\nProcessing leaf directory: {current}")
            for filename in filenames:
                file_path = current / filename
                ext = file_path.suffix.lower()
                if ext not in ALLOWED_EXT:
                    print(f"  Will delete: {file_path}")
                    if not dry_run:
                        try:
                            os.remove(file_path)
                            deleted_count += 1
                        except Exception as e:
                            print(f"    Error deleting {file_path}: {e}")
                    else:
                        deleted_count += 1
    return deleted_count

def main():
    parser = argparse.ArgumentParser(
        description="Deletes all non-image files in leaf subdirectories."
    )
    parser.add_argument("root_dir", type=str, help="Root directory to clean")
    parser.add_argument("--dry-run", action="store_true", help="Only show what would be deleted")
    args = parser.parse_args()

    root = Path(args.root_dir)
    if not root.exists() or not root.is_dir():
        print(f"Error: '{root}' does not exist or is not a directory.")
        return

    print(f"Scanning directory: {root}")
    print(f"Allowed extensions: {', '.join(sorted(ALLOWED_EXT))}")
    if args.dry_run:
        print("DRY-RUN MODE: no files will actually be deleted.\n")

    deleted = clean_leaf_directories(root, dry_run=args.dry_run)

    print(f"\n{'[DRY RUN] ' if args.dry_run else ''}Done. Deleted (or marked for deletion) files: {deleted}")

if __name__ == "__main__":
    main()
