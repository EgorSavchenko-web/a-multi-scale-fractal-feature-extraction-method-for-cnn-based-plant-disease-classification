from __future__ import annotations
import os
import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple


def is_hidden(name: str) -> bool:
    return name.startswith('.')


def count_extensions_in_dir(path: Path, hide_hidden: bool) -> Tuple[int, Dict[str, int]]:
    counter: Counter = Counter()
    total = 0
    try:
        for entry in os.scandir(path):
            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
                name = entry.name
                if hide_hidden and is_hidden(name):
                    continue
                ext = Path(name).suffix.lower()
                if ext == '':
                    ext = '<no_ext>'
                counter[ext] += 1
                total += 1
            except PermissionError:
                continue
    except PermissionError:
        return 0, {}
    return total, dict(counter)


def list_subdirs(path: Path, hide_hidden: bool) -> List[Path]:
    try:
        entries = [Path(entry.path) for entry in os.scandir(path) if entry.is_dir(follow_symlinks=False)]
    except PermissionError:
        return []
    if hide_hidden:
        entries = [e for e in entries if not is_hidden(e.name)]
    return sorted(entries, key=lambda p: p.name.lower())


def print_tree(path: Path, prefix: str = '', hide_hidden: bool = False, show_empty: bool = True) -> None:
    subdirs = list_subdirs(path, hide_hidden)
    name = path.name if path.name != '' else '.'

    if prefix == '':
        print(name)
    else:
        print(prefix + name)

    if not subdirs:
        total, ext_counts = count_extensions_in_dir(path, hide_hidden)
        if (not show_empty) and total == 0:
            return
        if total == 0:
            suffix = ' — 0 files'
        else:
            parts = [f"{ext}: {cnt}" for ext, cnt in sorted(ext_counts.items(), key=lambda x: (-x[1], x[0]))]
            suffix = f" — {total} files: " + ', '.join(parts)
        print(prefix + '    ' + suffix)
        return

    for i, sub in enumerate(subdirs):
        is_last = (i == len(subdirs) - 1)
        branch = '└── ' if is_last else '├── '
        print(prefix + branch + sub.name)
        if is_last:
            new_prefix = prefix + '    '
        else:
            new_prefix = prefix + '│   '
        _print_children(sub, new_prefix, hide_hidden, show_empty)


def _print_children(path: Path, prefix: str, hide_hidden: bool, show_empty: bool) -> None:
    subdirs = list_subdirs(path, hide_hidden)
    if not subdirs:
        total, ext_counts = count_extensions_in_dir(path, hide_hidden)
        if (not show_empty) and total == 0:
            return
        if total == 0:
            suffix = ' — 0 files'
        else:
            parts = [f"{ext}: {cnt}" for ext, cnt in sorted(ext_counts.items(), key=lambda x: (-x[1], x[0]))]
            suffix = f" — {total} files: " + ', '.join(parts)
        print(prefix + suffix)
        return

    for i, sub in enumerate(subdirs):
        is_last = (i == len(subdirs) - 1)
        branch = '└── ' if is_last else '├── '
        print(prefix + branch + sub.name)
        if is_last:
            new_prefix = prefix + '    '
        else:
            new_prefix = prefix + '│   '
        _print_children(sub, new_prefix, hide_hidden, show_empty)


def main() -> None:
    parser = argparse.ArgumentParser(description='Print directory tree structure and statistics for leaf subfolders (files not listed).')
    parser.add_argument('path', nargs='?', default='.', help='path to directory (default: current folder)')
    parser.add_argument('--hide-hidden', action='store_true', help='do not show hidden folders and files (starting with ".")')
    parser.add_argument('--no-empty', dest='show_empty', action='store_false', help='do not show leaf folders with 0 files')
    args = parser.parse_args()

    start = Path(args.path)
    if not start.exists():
        print(f"Path not found: {start}")
        return
    if not start.is_dir():
        print(f"Specified path is not a directory: {start}")
        return

    print_tree(start.resolve(), prefix='', hide_hidden=args.hide_hidden, show_empty=args.show_empty)


if __name__ == '__main__':
    main()
