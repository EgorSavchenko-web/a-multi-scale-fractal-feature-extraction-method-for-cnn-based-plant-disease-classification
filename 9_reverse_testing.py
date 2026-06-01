from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ACC_RE = re.compile(r"(?:Overall accuracy|FINAL_BEST_VAL_ACC)\s*:\s*([0-9]*\.?[0-9]+)")
CLASS_RE = re.compile(r"^\s*-\s*(\w+)\s+(\d+)/(\d+)\s+\(([0-9]*\.?[0-9]+)\)", re.MULTILINE)


@dataclass(frozen=True)
class RunSpec:
    dataset_name: str
    dataset_dir: Path
    use_fractal: bool

    @property
    def variant_name(self) -> str:
        return "with_maps" if self.use_fractal else "no_maps"

    @property
    def run_name(self) -> str:
        return f"{self.dataset_name}__{self.variant_name}"


def discover_datasets(root: Path) -> list[Path]:
    candidates = []
    for p in root.iterdir():
        if not p.is_dir():
            continue
        name = p.name.lower()
        if name.startswith("cnn_test_") or name.startswith("cnntest_"):
            candidates.append(p)
    return sorted(candidates)


def discover_test_dir(root: Path) -> Path:
    preferred = [
        "CNN_test",
        "CNNTest",
        "cnn_test",
        "cnntest",
    ]
    for name in preferred:
        p = root / name
        if p.is_dir():
            return p

    for p in root.iterdir():
        if p.is_dir() and p.name.lower() in {"cnn_test", "cnntest"}:
            return p

    raise RuntimeError(
        f"Could not find the final test folder in {root}. "
        "Expected something like CNN_test or CNNTest."
    )


def stream_command(cmd: list[str], cwd: Path | None = None, log_path: Path | None = None) -> int:
    log_file = log_path.open("w", encoding="utf-8") if log_path else None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if log_file:
                log_file.write(line)
                log_file.flush()
        return proc.wait()
    finally:
        if log_file:
            log_file.close()


def run_training(
    train_script: Path,
    dataset_dir: Path,
    out_dir: Path,
    work_dir: Path,
    use_fractal: bool,
    args: argparse.Namespace,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(train_script),
        "--data_dir", str(dataset_dir),
        "--out_dir", str(out_dir),
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--img_size", str(args.img_size),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--dropout", str(args.dropout),
        "--val_ratio", str(args.val_ratio),
        "--num_workers", str(args.num_workers),
        "--focal_gamma", str(args.focal_gamma),
        "--mixup_alpha", str(args.mixup_alpha),
        "--early_stop_patience", str(args.early_stop_patience),
        "--early_stop_min_delta", str(args.early_stop_min_delta),
        "--seed", str(args.seed),
        "--color_mode", args.color_mode,
        "--fractal_gray_mode", args.fractal_gray_mode,
        "--fract_scales", args.fract_scales,
        "--wtmm_wavelet", args.wtmm_wavelet,
        "--wtmm_maxima_percentile", str(args.wtmm_maxima_percentile),
        "--wtmm_ridge_radius", str(args.wtmm_ridge_radius),
        "--wtmm_q_min", str(args.wtmm_q_min),
        "--wtmm_q_max", str(args.wtmm_q_max),
        "--wtmm_q_steps", str(args.wtmm_q_steps),
    ]
    if use_fractal:
        cmd.extend(["--use_fractal", "--precompute_fractal"])
    if args.no_cuda:
        cmd.append("--no_cuda")
    if args.use_frac_contrast:
        cmd.append("--use_frac_contrast")

    print(f"\n=== Training: {dataset_dir.name} | {('with maps' if use_fractal else 'no maps')} ===")
    print(" ".join(cmd))
    rc = stream_command(cmd, cwd=work_dir, log_path=out_dir / "training.log")
    if rc != 0:
        raise RuntimeError(f"Training failed for {dataset_dir.name} ({'with_maps' if use_fractal else 'no_maps'}), exit code {rc}")


def find_best_model_file(out_dir: Path) -> Path:
    candidates = [
        out_dir / "best_model.pth",
        out_dir / "best_model.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    pths = sorted(out_dir.glob("*.pth"))
    if pths:
        return pths[0]
    raise FileNotFoundError(f"No model checkpoint found in {out_dir}")


def copy_named_model(best_model: Path, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_model, target_path)


def parse_accuracy(report_text: str) -> float | None:
    matches = ACC_RE.findall(report_text)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except Exception:
        return None


def run_evaluation(
    eval_script: Path,
    model_path: Path,
    test_dir: Path,
    report_dir: Path,
    classes: list[str],
    args: argparse.Namespace,
) -> tuple[float | None, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    txt_path = report_dir / "report.txt"

    cmd = [
        sys.executable,
        str(eval_script),
        "--test_dir", str(test_dir),
        "--model_path", str(model_path),
        "--batch_size", str(args.eval_batch_size),
        "--num_workers", str(args.num_workers),
        "--img_size", str(args.img_size),
        "--seed", str(args.seed),
        "--output_dir", str(report_dir / "metrics"),
        "--save_csv",
        "--classes",
        *classes,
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
    if args.no_cuda:
        cmd.append("--no_cuda")
    if args.no_cache_fractal:
        cmd.append("--no_cache_fractal")

    print(f"\n=== Evaluating on {test_dir.name} ===")
    print(" ".join(cmd))

    with txt_path.open("w", encoding="utf-8") as f:
        f.write(f"MODEL: {model_path}\n")
        f.write(f"TEST_DIR: {test_dir}\n")
        f.write(f"CLASSES: {', '.join(classes)}\n")
        f.write(f"COMMAND: {' '.join(cmd)}\n\n")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            f.write(line)
        rc = proc.wait()
        f.write(f"\nRETURN_CODE: {rc}\n")

    if rc != 0:
        raise RuntimeError(f"Evaluation failed for {model_path}, exit code {rc}")

    text = txt_path.read_text(encoding="utf-8", errors="replace")
    acc = parse_accuracy(text)
    return acc, txt_path


def get_classes_from_root(root: Path) -> list[str]:
    classes = sorted([p.name for p in root.iterdir() if p.is_dir()])
    if not classes:
        raise RuntimeError(f"No class subfolders found in {root}")
    return classes


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate 16 reverse-testing models.")
    parser.add_argument(
        "--datasets_root",
        type=Path,
        default=None,
        help="Folder containing CNN_test_* datasets. Defaults to the script directory.",
    )
    parser.add_argument(
        "--test_dir",
        type=Path,
        default=None,
        help="CNN_test folder used for final evaluation. Defaults to a sibling folder next to the script.",
    )
    parser.add_argument("--train_script", type=Path, default=None)
    parser.add_argument("--eval_script", type=Path, default=None)
    parser.add_argument("--output_root", type=Path, default=None)

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--focal_gamma", type=float, default=1.5)
    parser.add_argument("--mixup_alpha", type=float, default=0.2)
    parser.add_argument("--early_stop_patience", type=int, default=5)
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--fract_scales", type=str, default="16,32,64")
    parser.add_argument("--wtmm_wavelet", choices=["gaus1", "gaus2", "mexh"], default="gaus1")
    parser.add_argument("--wtmm_maxima_percentile", type=float, default=75.0)
    parser.add_argument("--wtmm_ridge_radius", type=int, default=1)
    parser.add_argument("--wtmm_q_min", type=float, default=-2.0)
    parser.add_argument("--wtmm_q_max", type=float, default=2.0)
    parser.add_argument("--wtmm_q_steps", type=int, default=5)
    parser.add_argument("--color_mode", choices=["RGB", "NoGreen", "RB"], default="RGB")
    parser.add_argument(
        "--fractal_gray_mode",
        choices=["RGB", "NoGreen", "RedOnly", "BlueOnly", "LAB_L"],
        default="RGB",
    )

    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--no_cache_fractal", action="store_true")
    parser.add_argument("--use_frac_contrast", action="store_true")
    parser.add_argument("--skip_existing", action="store_true", help="Skip a run if its final model already exists.")

    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    datasets_root = (args.datasets_root if args.datasets_root is not None else base_dir).resolve()
    test_dir = (args.test_dir if args.test_dir is not None else discover_test_dir(base_dir)).resolve()
    train_script = (args.train_script if args.train_script is not None else base_dir / "plant_disease_classifier_wtmm_6_channels.py").resolve()
    eval_script = (args.eval_script if args.eval_script is not None else base_dir / "evaluate_cnn_test_6_channels.py").resolve()
    output_root = (args.output_root if args.output_root is not None else base_dir / "MODELS_reverse_testing").resolve()

    if not datasets_root.exists():
        raise FileNotFoundError(datasets_root)
    if not test_dir.exists():
        raise FileNotFoundError(test_dir)
    if not train_script.exists():
        raise FileNotFoundError(train_script)
    if not eval_script.exists():
        raise FileNotFoundError(eval_script)

    classes = get_classes_from_root(test_dir)
    datasets = discover_datasets(datasets_root)
    if not datasets:
        raise RuntimeError(f"No CNN_test_* datasets found under {datasets_root}")

    print(f"Found {len(datasets)} datasets:")
    for d in datasets:
        print(f"  - {d.name}")
    print(f"Test set classes: {classes}")

    output_root.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, str]] = []

    for dataset_dir in datasets:
        for use_fractal in (False, True):
            spec = RunSpec(dataset_name=dataset_dir.name, dataset_dir=dataset_dir, use_fractal=use_fractal)

            run_root = output_root / spec.run_name
            model_dir = run_root / "model"
            work_dir = run_root / "work"
            eval_dir = run_root / "evaluation"

            final_model_name = f"{spec.dataset_name}_{spec.variant_name}.pth"
            final_model_path = model_dir / final_model_name
            report_txt = eval_dir / "report.txt"

            if args.skip_existing and final_model_path.exists() and report_txt.exists():
                print(f"\nSkipping existing run: {spec.run_name}")
                continue

            run_training(
                train_script=train_script,
                dataset_dir=dataset_dir,
                out_dir=model_dir,
                work_dir=work_dir,
                use_fractal=use_fractal,
                args=args,
            )

            best_model = find_best_model_file(model_dir)
            copy_named_model(best_model, final_model_path)

            acc, txt_path = run_evaluation(
                eval_script=eval_script,
                model_path=final_model_path,
                test_dir=test_dir,
                report_dir=eval_dir,
                classes=classes,
                args=args,
            )

            summary_rows.append(
                {
                    "dataset": dataset_dir.name,
                    "variant": spec.variant_name,
                    "model_path": str(final_model_path),
                    "report_path": str(txt_path),
                    "accuracy": "" if acc is None else f"{acc:.6f}",
                }
            )

    summary_path = output_root / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "variant", "model_path", "report_path", "accuracy"])
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nDone. Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
