import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Set
from datetime import datetime

import numpy as np
from tqdm import tqdm


def find_model_paths(models_root: Path) -> List[Path]:
    return list(models_root.rglob("best_model.pth"))


def find_test_dirs(test_root: Path, prefix: str = "CNN_test") -> List[Path]:
    if not test_root.exists():
        print(f"Warning: test root {test_root} does not exist.")
        return []
    return [p for p in test_root.iterdir() if p.is_dir() and p.name.startswith(prefix)]


def load_checkpoint(checkpoint_path: Path) -> Set[Tuple[str, str]]:
    if checkpoint_path.exists():
        with open(checkpoint_path, "r") as f:
            data = json.load(f)
        completed = {tuple(item) for item in data.get("completed", [])}
        return completed
    return set()


def save_checkpoint(checkpoint_path: Path, completed: Set[Tuple[str, str]]):
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_path, "w") as f:
        json.dump({"completed": list(completed)}, f, indent=2)


def run_evaluation(
    model_path: Path,
    test_dir: Path,
    evaluate_script: Path,
    output_dir: Path,
    extra_args: List[str],
) -> Tuple[bool, str, Dict]:

    model_name = model_path.parent.name
    test_name = test_dir.name
    combo_out = output_dir / model_name / test_name
    combo_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(evaluate_script),
        "--test_dir", str(test_dir),
        "--model_path", str(model_path),
        "--output_dir", str(combo_out),
        "--save_csv",
    ] + extra_args

    print(f"\n>>> Running: {model_name} on {test_name} ...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout + result.stderr
    print(output)

    if result.returncode != 0:
        print(f"!!! ERROR: evaluation failed (code {result.returncode})")
        return False, output, {}

    acc = None
    for line in output.splitlines():
        if "Overall accuracy:" in line:
            parts = line.split()
            for i, part in enumerate(parts):
                if part == "accuracy:" and i + 1 < len(parts):
                    acc = float(parts[i + 1])
                    break
            break

    cm_path = combo_out / "confusion_matrix.csv"
    predictions_path = combo_out / "predictions.csv"

    results = {
        "model": model_name,
        "test_dir": test_name,
        "accuracy": acc if acc is not None else float("nan"),
        "confusion_matrix_path": str(cm_path) if cm_path.exists() else "",
        "predictions_path": str(predictions_path) if predictions_path.exists() else "",
        "output_dir": str(combo_out),
    }

    if predictions_path.exists():
        try:
            with open(predictions_path, "r") as f:
                reader = csv.DictReader(f)
                correct = 0
                total = 0
                class_correct = {}
                class_total = {}
                for row in reader:
                    true = row["true_class"]
                    pred = row["pred_class"]
                    total += 1
                    if true == pred:
                        correct += 1
                    class_total[true] = class_total.get(true, 0) + 1
                    if true == pred:
                        class_correct[true] = class_correct.get(true, 0) + 1
                per_class = {}
                for cls in class_total:
                    acc_cls = class_correct.get(cls, 0) / class_total[cls]
                    per_class[cls] = acc_cls
                results["per_class_accuracy"] = per_class
        except Exception as e:
            print(f"Warning: could not parse {predictions_path}: {e}")

    return True, output, results


def main():
    parser = argparse.ArgumentParser(description="Batch evaluate all models on all CNN_test datasets.")
    parser.add_argument("--models_root", type=str, default="./MODELS", help="Root folder containing model subfolders with best_model.pth")
    parser.add_argument("--test_root", type=str, default="./", help="Root folder where CNN_test* folders are located")
    parser.add_argument("--evaluate_script", type=str, default="./evaluate_cnn_test_6_channels.py", help="Path to evaluate script")
    parser.add_argument("--output_root", type=str, default="./evaluation_results", help="Where to store per-run outputs and final results")
    parser.add_argument("--checkpoint_file", type=str, default="./evaluation_checkpoint.json", help="Checkpoint file for resuming")
    parser.add_argument("--final_results_file", type=str, default="./all_evaluation_results.csv", help="Final aggregated CSV")
    parser.add_argument("--skip_existing", action="store_true", help="Skip if output_dir already exists (in addition to checkpoint)")
    parser.add_argument("--extra", action="append", default=[], help="Extra arguments passed to evaluate script (e.g., --no_cuda). Can be repeated.")
    parser.add_argument("--classes", nargs="*", default=["bacteria", "fungi", "healthy", "parasites", "viruses"], help="Class names order")
    parser.add_argument("--fract_scales", type=str, default="16,32,64", help="WTMM scales")
    parser.add_argument("--color_mode", type=str, default="RGB", choices=["RGB", "NoGreen", "RB"])
    parser.add_argument("--fractal_gray_mode", type=str, default="RGB", choices=["RGB", "NoGreen", "RedOnly", "BlueOnly", "LAB_L"])
    parser.add_argument("--wtmm_wavelet", type=str, default="gaus1")
    parser.add_argument("--wtmm_maxima_percentile", type=float, default=75.0)
    parser.add_argument("--wtmm_ridge_radius", type=int, default=1)
    parser.add_argument("--wtmm_q_min", type=float, default=-2.0)
    parser.add_argument("--wtmm_q_max", type=float, default=2.0)
    parser.add_argument("--wtmm_q_steps", type=int, default=5)
    parser.add_argument("--no_cache_fractal", action="store_true")
    parser.add_argument("--no_cuda", action="store_true")

    args = parser.parse_args()

    models_root = Path(args.models_root)
    test_root = Path(args.test_root)
    evaluate_script = Path(args.evaluate_script)
    output_root = Path(args.output_root)
    checkpoint_path = Path(args.checkpoint_file)

    if not evaluate_script.exists():
        print(f"Error: evaluate script not found at {evaluate_script}")
        sys.exit(1)

    model_paths = find_model_paths(models_root)
    if not model_paths:
        print(f"No best_model.pth found under {models_root}")
        sys.exit(1)
    print(f"Found {len(model_paths)} model(s).")

    test_dirs = find_test_dirs(test_root)
    if not test_dirs:
        print(f"No CNN_test* folders found under {test_root}")
        sys.exit(1)
    print(f"Found {len(test_dirs)} test dataset(s): {[d.name for d in test_dirs]}")

    completed = load_checkpoint(checkpoint_path)
    print(f"Checkpoint: {len(completed)} combinations already completed.")

    all_combinations = [(mp, td) for mp in model_paths for td in test_dirs]
    pending = [c for c in all_combinations if (str(c[0]), str(c[1])) not in completed]

    if args.skip_existing:
        def output_exists(model_path, test_dir):
            model_name = model_path.parent.name
            test_name = test_dir.name
            out_dir = output_root / model_name / test_name
            return out_dir.exists()
        pending = [c for c in pending if not output_exists(c[0], c[1])]

    print(f"Total combinations: {len(all_combinations)}")
    print(f"Pending: {len(pending)}")

    if not pending:
        print("Nothing to run.")
    else:
        extra_args = args.extra.copy()
        extra_args += [
            "--classes", *args.classes,
            "--fract_scales", args.fract_scales,
            "--color_mode", args.color_mode,
            "--fractal_gray_mode", args.fractal_gray_mode,
            "--wtmm_wavelet", args.wtmm_wavelet,
            "--wtmm_maxima_percentile", str(args.wtmm_maxima_percentile),
            "--wtmm_ridge_radius", str(args.wtmm_ridge_radius),
            "--wtmm_q_min", str(args.wtmm_q_min),
            "--wtmm_q_max", str(args.wtmm_q_max),
            "--wtmm_q_steps", str(args.wtmm_q_steps),
        ]
        if args.no_cache_fractal:
            extra_args.append("--no_cache_fractal")
        if args.no_cuda:
            extra_args.append("--no_cuda")

        all_results = []
        for model_path, test_dir in tqdm(pending, desc="Overall progress", unit="combo"):
            key = (str(model_path), str(test_dir))
            success, output, results = run_evaluation(
                model_path, test_dir, evaluate_script, output_root, extra_args
            )
            if success:
                all_results.append(results)
                completed.add(key)
                save_checkpoint(checkpoint_path, completed)
                if "accuracy" in results:
                    print(f"✓ {results['model']} / {results['test_dir']} -> accuracy = {results['accuracy']:.4f}")
                else:
                    print(f"✓ {results['model']} / {results['test_dir']} -> completed (accuracy unknown)")
            else:
                print(f"✗ Failed for {model_path.parent.name} / {test_dir.name}")

    print("\nAggregating final results...")
    final_rows = []
    for model_path in model_paths:
        model_name = model_path.parent.name
        for test_dir in test_dirs:
            test_name = test_dir.name
            out_dir = output_root / model_name / test_name
            pred_csv = out_dir / "predictions.csv"
            cm_csv = out_dir / "confusion_matrix.csv"
            if not pred_csv.exists():
                continue
            try:
                with open(pred_csv, "r") as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)
                total = len(rows)
                correct = sum(1 for r in rows if r["true_class"] == r["pred_class"])
                acc = correct / total if total else 0.0
            except Exception:
                acc = float("nan")

            row = {
                "model": model_name,
                "test_set": test_name,
                "accuracy": acc,
                "total_images": total,
                "correct": correct,
                "predictions_csv": str(pred_csv),
                "confusion_matrix_csv": str(cm_csv),
                "output_dir": str(out_dir),
            }
            final_rows.append(row)

    final_csv = Path(args.final_results_file)
    final_csv.parent.mkdir(parents=True, exist_ok=True)
    if final_rows:
        with open(final_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=final_rows[0].keys())
            writer.writeheader()
            writer.writerows(final_rows)
        print(f"Final aggregated results saved to {final_csv}")
    else:
        print("No results found for aggregation.")


if __name__ == "__main__":
    main()
