from pathlib import Path
import hashlib
import random
import math
import re
import shutil
import sys
import time
from collections import defaultdict

try:
    from PIL import Image, UnidentifiedImageError
except Exception:
    print("This script requires Pillow. Install with: pip install pillow", file=sys.stderr)
    raise

try:
    from tqdm.auto import tqdm
    TQDM_AVAILABLE = True
except Exception:
    TQDM_AVAILABLE = False

ROOT_TRAIN = Path('CNN_dataset_root')
ROOT_TEST = Path('CNN_test')
LABELS = {'bacteria', 'viruses', 'fungi', 'parasites', 'healthy'}
SAMPLE_RATIO = 0.01
HASH_MODE = 'pixels'

def file_sha256(path: Path, chunk_size=8192):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def image_pixel_sha256(path: Path):
    try:
        with Image.open(path) as im:
            im_conv = im.convert('RGB')
            data = im_conv.tobytes()
            h = hashlib.sha256()
            h.update(f"{im_conv.size[0]}x{im_conv.size[1]}|RGB|".encode())
            h.update(data)
            return h.hexdigest()
    except (UnidentifiedImageError, OSError):
        return file_sha256(path)

def prog_iter(iterable, total=None, desc=None):
    if TQDM_AVAILABLE:
        yield from tqdm(iterable, total=total, desc=desc)
    else:
        if total is None:
            total = len(list(iterable))
            iterable = iter(iterable)
        start = time.time()
        for i, item in enumerate(iterable, 1):
            if i == 1 or i % 50 == 0 or i == total:
                elapsed = time.time() - start
                pct = (i / total) * 100 if total else 0
                sys.stdout.write(f"\r{desc or ''}: {i}/{total} ({pct:.1f}%) elapsed {elapsed:.1f}s")
                sys.stdout.flush()
            yield item
        if total:
            sys.stdout.write("\n")

def find_leaf_dirs(root: Path):
    leafs = []
    for dirpath, dirnames, filenames in os_walk(root):
        if filenames and not dirnames:
            leafs.append(Path(dirpath))
    return leafs

def os_walk(root: Path):
    import os
    for dirpath, dirnames, filenames in os.walk(root):
        if any(part.startswith('.') for part in Path(dirpath).parts):
            continue
        yield dirpath, dirnames, filenames

def list_files(directory: Path):
    return [p for p in directory.iterdir() if p.is_file()]

SEQ_RE = re.compile(r".*_(\d+)(\.[A-Za-z0-9]+)?$")

def next_seq_in_dir(dest_dir: Path, prefix_startswith: str):
    if not dest_dir.exists():
        return 1
    max_idx = 0
    for p in dest_dir.iterdir():
        if not p.is_file():
            continue
        name = p.name
        if not name.startswith(prefix_startswith):
            continue
        m = re.search(r"_(\d+)(?=\.[^.]+$)", name)
        if m:
            try:
                idx = int(m.group(1))
                if idx > max_idx:
                    max_idx = idx
            except Exception:
                pass
    return max_idx + 1

def next_seq_scan_once(dest_dir: Path, prefix: str):
    return next_seq_in_dir(dest_dir, prefix)

def build_name(prefix: str, seq: int, ext: str):
    return f"{prefix}_{seq}{ext}"

def already_named_correctly(name: str, prefix: str):
    return name.startswith(prefix + "_") and bool(re.search(r"_\d+(?=\.[^.]+$)", name))

import os

def convert_to_jpg(root: Path):
    print(f"Converting images to .jpg under {root}...")
    files = [p for p in root.rglob('*') if p.is_file() and p.suffix.lower() != '.jpg']
    converted = 0
    total = len(files)
    for p in prog_iter(files, total=total, desc=f"Converting ({root.name})"):
        try:
            with Image.open(p) as im:
                im = im.convert('RGB')
                new_path = p.with_suffix('.jpg')
                if new_path.exists():
                    try:
                        p.unlink()
                    except Exception:
                        pass
                else:
                    try:
                        im.save(new_path, 'JPEG', quality=95)
                        p.unlink()
                    except Exception:
                        continue
                converted += 1
        except Exception:
            continue
    print(f"Converted {converted} images to .jpg under {root}.")

def remove_empty_dirs(root: Path):
    print(f"Removing empty directories under {root}...")
    removed = 0
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        path = Path(dirpath)
        if path == root:
            continue
        if not any(path.iterdir()):
            try:
                path.rmdir()
                removed += 1
            except Exception:
                pass
    print(f"Removed {removed} empty directories under {root}.")

def main():
    if not ROOT_TRAIN.exists():
        print(f"Train root {ROOT_TRAIN} does not exist. Exiting.")
        return
    ROOT_TEST.mkdir(parents=True, exist_ok=True)

    convert_to_jpg(ROOT_TRAIN)
    convert_to_jpg(ROOT_TEST)

    print("Phase 1: Sampling 1% from each leaf folder and moving to CNN_test if label matches...")
    leaf_dirs = find_leaf_dirs(ROOT_TRAIN)
    print(f"Found {len(leaf_dirs)} leaf directories under {ROOT_TRAIN}.")

    moved_count = 0
    renamed_count = 0

    test_has_files = False
    if ROOT_TEST.exists():
        for _p in ROOT_TEST.rglob('*'):
            if _p.is_file():
                test_has_files = True
                break

    if test_has_files:
        print(f"Skipping sampling/move phase because {ROOT_TEST} already contains files.")
        test_seq_counters = {}
    else:
        test_seq_counters = {}
        for leaf in prog_iter(leaf_dirs, total=len(leaf_dirs), desc="Leaf dirs"):
            files = list_files(leaf)
            if not files:
                continue
            n = len(files)
            sample_count = max(1, math.ceil(n * SAMPLE_RATIO))
            sample_count = min(sample_count, n)
            sampled = random.sample(files, sample_count)

            leaf_name = leaf.name.lower()
            for src in sampled:
                if leaf_name not in LABELS:
                    continue
                label = leaf_name
                dest_label_dir = ROOT_TEST / label
                dest_label_dir.mkdir(parents=True, exist_ok=True)

                prefix = f"CNN_test_{label}"
                key = str(dest_label_dir.resolve()) + "|" + prefix
                if key not in test_seq_counters:
                    test_seq_counters[key] = next_seq_scan_once(dest_label_dir, prefix)

                seq = test_seq_counters[key]
                ext = src.suffix.lower()
                new_name = build_name(prefix, seq, ext)
                dest = dest_label_dir / new_name
                while dest.exists():
                    seq += 1
                    new_name = build_name(prefix, seq, ext)
                    dest = dest_label_dir / new_name

                test_seq_counters[key] = seq + 1
                try:
                    shutil.move(str(src), str(dest))
                    moved_count += 1
                    renamed_count += 1
                except Exception as e:
                    print(f"Failed to move {src} -> {dest}: {e}", file=sys.stderr)

    print(f"Sampling/move phase done. Moved {moved_count} files to {ROOT_TEST}.")

    print("Phase 2: Renaming remaining files in training set.")

    total_files = 0
    train_files = []
    for dirpath, dirnames, filenames in os_walk(ROOT_TRAIN):
        for fname in filenames:
            total_files += 1
            train_files.append((Path(dirpath), fname))

    seq_counters = {}
    for dirpath, fname in prog_iter(train_files, total=total_files, desc="Renaming train"):
        src = dirpath / fname
        try:
            rel = dirpath.relative_to(ROOT_TRAIN)
            parts = rel.parts
            top_folder = parts[0] if parts else dirpath.name
            leaf_folder = parts[-1] if parts else dirpath.name
        except Exception:
            top_folder = dirpath.name
            leaf_folder = dirpath.name

        prefix = f"CNN_dataset_root_{top_folder}_{leaf_folder}"
        if already_named_correctly(fname, prefix):
            continue

        key = str(dirpath.resolve()) + "|" + prefix
        if key not in seq_counters:
            seq_counters[key] = next_seq_scan_once(dirpath, prefix)

        seq = seq_counters[key]
        ext = Path(fname).suffix.lower()
        dest = dirpath / build_name(prefix, seq, ext)
        while dest.exists():
            seq += 1
            dest = dirpath / build_name(prefix, seq, ext)

        seq_counters[key] = seq + 1
        try:
            src.rename(dest)
        except Exception:
            pass

    print("Phase 3: Deduplicating by content.")
    all_files = []
    for root in [ROOT_TEST, ROOT_TRAIN]:
        if root.exists():
            all_files.extend([p for p in root.rglob('*') if p.is_file()])

    size_groups = defaultdict(list)
    for p in all_files:
        try:
            size_groups[p.stat().st_size].append(p)
        except OSError:
            pass

    seen = {}
    for paths in size_groups.values():
        if len(paths) < 2:
            continue
        for p in paths:
            h = image_pixel_sha256(p)
            if h in seen:
                if ROOT_TEST in p.parents and ROOT_TEST not in seen[h].parents:
                    seen[h].unlink()
                    seen[h] = p
                else:
                    p.unlink()
            else:
                seen[h] = p

    remove_empty_dirs(ROOT_TRAIN)

    print("All steps completed.")

if __name__ == '__main__':
    main()
