import argparse
import sys
import os
import random
import shutil
import time
import math
import csv
import subprocess
from pathlib import Path

try:
    from tqdm import tqdm
    _tqdm = True
except Exception:
    _tqdm = False

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

def find_image_files(dataset_root: Path):
    imgs = []
    for root, _, files in os.walk(dataset_root):
        for f in files:
            if Path(f).suffix.lower() in IMG_EXTS:
                full = Path(root) / f
                imgs.append(full.relative_to(dataset_root))
    return imgs

def copy_with_progress(src_root: Path, dst_root: Path, rel_paths):
    dst_root.mkdir(parents=True, exist_ok=True)
    iterator = rel_paths
    if _tqdm:
        iterator = tqdm(rel_paths, desc="Copying subset", unit="files")
    for rel in iterator:
        src = src_root / rel
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        stem = src.stem
        parent = src.parent
        candidates = [
            parent / (stem + '.fractal.npy'),
            parent / (stem + '.npy'),
            parent / (stem + '.fractal.npy')
        ]
        for c in candidates:
            if c.exists():
                dst_c = dst_root / c.relative_to(src_root)
                dst_c.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(c, dst_c)
                except Exception:
                    pass

def sample_subset_paths(dataset_root: Path, subset_size: int):
    imgs = find_image_files(dataset_root)
    if not imgs:
        raise RuntimeError(f"No images found in {dataset_root}")
    if subset_size >= len(imgs):
        print(f"Requested subset_size >= total images ({len(imgs)}). Using full dataset.")
        return imgs
    return random.sample(imgs, subset_size)

def run_training(python_exec, plant_script, data_dir, num_workers, batch_size, epochs, extra_args, timeout_s):
    cmd = [python_exec, str(plant_script),
           "--data_dir", str(data_dir),
           "--use_fractal",
           "--num_workers", str(num_workers),
           "--batch_size", str(batch_size),
           "--epochs", str(epochs)]
    if extra_args:
        cmd += extra_args
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_s)
        duration = time.time() - t0
        success = proc.returncode == 0
        out = proc.stdout
        return success, duration, out
    except subprocess.TimeoutExpired as e:
        return False, time.time() - t0, f"TIMEOUT: {e}"
    except Exception as e:
        return False, time.time() - t0, str(e)

def human_time(s):
    if s is None:
        return "N/A"
    s = int(s)
    h = s // 3600
    m = (s % 3600) // 60
    sec = s % 60
    if h:
        return f"{h}h{m}m"
    if m:
        return f"{m}m{sec}s"
    return f"{sec}s"

def main():
    parser = argparse.ArgumentParser(description="Quick benchmark runner for plant_disease_classifier.py")
    parser.add_argument("--plant_script", required=True, help="Path to plant_disease_classifier.py")
    parser.add_argument("--dataset", required=True, help="Path to CNN_dataset_root (original)")
    parser.add_argument("--out_dir", required=True, help="Where to put subset and results")
    parser.add_argument("--num_workers", nargs="+", type=int, default=[4,5,6,7,8], help="num_workers to test (default [4,6,8])")
    parser.add_argument("--batch_sizes", nargs="+", type=int, default=[64,68,70,72,74,76,78,80,82,84,86,88], help="batch sizes to test (default [64,80])")
    parser.add_argument("--subset_size", type=int, default=None, help="Images to copy to subset (default computed)")
    parser.add_argument("--min_batches", type=int, default=50, help="Target minimum batches for subset sizing (default 50)")
    parser.add_argument("--warmup_runs", type=int, default=1, help="Warmup runs per config (default 1)")
    parser.add_argument("--repeat", type=int, default=1, help="Measured repeats per config (default 1)")
    parser.add_argument("--timeout_min", type=int, default=30, help="Timeout per run in minutes (default 30)")
    parser.add_argument("--python_exec", default=sys.executable, help="Python executable to use")
    parser.add_argument("--extra_args", nargs=argparse.REMAINDER, help="Extra args appended to plant script")
    parser.add_argument("--skip_copy", action="store_true", help="If set, use existing benchmark_subset in out_dir and do not copy")
    args = parser.parse_args()

    random.seed(42)

    plant_script = Path(args.plant_script)
    if not plant_script.exists():
        print("ERROR: plant_script not found:", plant_script)
        sys.exit(2)

    dataset = Path(args.dataset)
    if not dataset.exists():
        print("ERROR: dataset not found:", dataset)
        sys.exit(3)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_dir = out_dir / "benchmark_subset"

    max_bs = max(args.batch_sizes)
    if args.subset_size is None:
        estimated = max_bs * args.min_batches
        args.subset_size = min(estimated, 8000)
        print(f"subset_size not set - auto computed: {args.subset_size} (max_bs={max_bs}, min_batches={args.min_batches})")
    else:
        print(f"subset_size set: {args.subset_size}")

    if bench_dir.exists() and args.skip_copy:
        print(f"Using existing subset: {bench_dir} (skip_copy=True)")
    else:
        if bench_dir.exists():
            print(f"Note: {bench_dir} already exists. Will overwrite (delete and copy anew).")
            try:
                shutil.rmtree(bench_dir)
            except Exception as e:
                print("Failed to delete old subset:", e)
                sys.exit(4)
        print("Sampling and copying subset...")
        sampled = sample_subset_paths(dataset, args.subset_size)
        copy_with_progress(dataset, bench_dir, sampled)
        n_files = sum(1 for _ in bench_dir.rglob("*") if _.is_file() and _.suffix.lower() in IMG_EXTS)
        print(f"Copied images: {n_files}")

    subset_count = sum(1 for _ in bench_dir.rglob("*") if _.is_file() and _.suffix.lower() in IMG_EXTS)
    if subset_count == 0:
        print("No images in subset. Check path/copying.")
        sys.exit(5)
    print(f"Total images in subset: {subset_count}")

    configs = []
    for nw in args.num_workers:
        for bs in args.batch_sizes:
            configs.append((nw, bs))
    total = len(configs)
    print(f"Will test {total} configurations: {configs}")

    timeout_s = args.timeout_min * 60
    results = []

    cfg_idx = 0
    for (nw, bs) in configs:
        cfg_idx += 1
        print(f"\n[{cfg_idx}/{total}] Testing config num_workers={nw}, batch_size={bs}")
        ok = True
        for w in range(args.warmup_runs):
            print(f"  Warmup {w+1}/{args.warmup_runs} (epochs=1) ...", end=" ", flush=True)
            success, dur, out = run_training(args.python_exec, plant_script, bench_dir, nw, bs, 1, args.extra_args or [], timeout_s)
            if success:
                print(f"OK ({human_time(dur)})")
            else:
                print(f"FAIL ({human_time(dur)}) — skipping config")
                print("  Output (truncated):\n", out[:1000])
                ok = False
                break

        measured_times = []
        if ok:
            for r in range(args.repeat):
                print(f"  Measured run {r+1}/{args.repeat} (epochs=1) ...", end=" ", flush=True)
                success, dur, out = run_training(args.python_exec, plant_script, bench_dir, nw, bs, 1, args.extra_args or [], timeout_s)
                if success:
                    print(f"OK ({human_time(dur)})")
                    measured_times.append(dur)
                else:
                    print(f"FAIL ({human_time(dur)})")
                    print("  Output (truncated):\n", out[:2000])
                    ok = False
                    break

        batches = math.ceil(subset_count / bs)
        if measured_times:
            avg_epoch = sum(measured_times) / len(measured_times)
            sec_per_batch = avg_epoch / batches if batches > 0 else float('inf')
        else:
            avg_epoch = None
            sec_per_batch = float('inf')

        results.append({
            "num_workers": nw,
            "batch_size": bs,
            "subset_images": subset_count,
            "batches": batches,
            "ok": ok and bool(measured_times),
            "avg_epoch_s": avg_epoch,
            "sec_per_batch": sec_per_batch
        })

        time.sleep(2.0)

    results_sorted = sorted(results, key=lambda x: (not x["ok"], x["sec_per_batch"]))

    csv_path = out_dir / "benchmark_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["num_workers","batch_size","subset_images","batches","ok","avg_epoch_s","sec_per_batch"])
        writer.writeheader()
        for r in results_sorted:
            writer.writerow(r)

    print("\nBenchmark finished. Results (faster at top):")
    for r in results_sorted:
        status = "OK" if r["ok"] else "FAIL"
        aps = f"{r['avg_epoch_s']:.1f}s" if r['avg_epoch_s'] is not None else "N/A"
        spb = f"{r['sec_per_batch']:.4f}" if r['sec_per_batch'] != float('inf') else "N/A"
        print(f"  nw={r['num_workers']:2d} bs={r['batch_size']:3d} -> sec/batch={spb} (epoch {aps}) [{status}]")

    print(f"\nCSV saved: {csv_path}")
    best = next((x for x in results_sorted if x["ok"]), None)
    if best:
        print(f"Recommendation: num_workers={best['num_workers']}, batch_size={best['batch_size']}, sec_per_batch={best['sec_per_batch']:.4f}")
    else:
        print("No successful configurations found. Check CSV for details.")

if __name__ == "__main__":
    main()
