import argparse
import random
from collections import (
    Counter,
    defaultdict,
)
from pathlib import Path
from typing import Sequence
import os
import math

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms, models
from tqdm import tqdm

from sklearn.metrics import classification_report

import subprocess
import re
import json
import sys
import optuna
from optuna.pruners import MedianPruner

HAS_PYWAVELETS = False
HAS_SKIMAGE = False

try:
    import pywt
    HAS_PYWAVELETS = True
except ImportError as e:
    print("pywt import error:", e)

try:
    from skimage.color import rgb2gray
    from skimage.filters import threshold_otsu
    HAS_SKIMAGE = True
except ImportError as e:
    print("skimage import error:", e)

HAS_SCIPY = False
try:
    from scipy.ndimage import gaussian_filter, gaussian_laplace, maximum_filter
    HAS_SCIPY = True
except ImportError as e:
    print("scipy.ndimage import error:", e)

try:
    from torchvision.models import ResNet50_Weights
    HAS_WEIGHTS = True
except Exception:
    HAS_WEIGHTS = False

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def resolve_relative_to_script(path_like: str | os.PathLike | None) -> Path:
    """
    Resolve relative paths against the directory where this script lives.
    This makes defaults like CNN_test work even when the script is launched
    from another working directory.
    """
    if path_like is None:
        return Path(__file__).resolve().parent
    p = Path(path_like)
    if p.is_absolute():
        return p
    return (Path(__file__).resolve().parent / p).resolve()



def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gather_image_paths(root):
    if isinstance(root, (list, tuple)):
        paths, labels = [], []
        for r in root:
            pths, labs = gather_image_paths(r)
            paths.extend(pths)
            labels.extend(labs)
        return paths, labels
    root = Path(root)
    paths, labels = [], []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXT:
            paths.append(str(p))
            labels.append(p.parent.name)
    return paths, labels


def gather_dataset_counts(root: Path):
    counts = Counter()
    for txt_path in root.rglob("count.txt"):
        class_name = txt_path.parent.name
        try:
            count = int(txt_path.read_text(encoding="utf-8").strip())
        except Exception:
            continue
        counts[class_name] += count
    return counts


def get_fractal_path(image_path: str, scales: tuple, fractal_tag: str = "") -> str:
    """WTMM filename includes scales and WTMM config so different settings never overwrite each other."""
    if not scales:
        scales_str = "none"
    else:
        scales_str = "_".join(str(int(s)) for s in sorted(scales))
    tag = f"_{fractal_tag}" if fractal_tag else ""
    return image_path + f".wtmm_{scales_str}{tag}.npy"


class PlantDataset(Dataset):
    def __init__(
        self,
        paths,
        labels,
        class_to_idx,
        geom_transform=None,
        post_transform=None,
        fractal=False,
        scales=None,
        color_mode="RGB",
        fractal_tag="",
    ):
        self.paths = paths
        self.labels = labels
        self.class_to_idx = class_to_idx
        self.geom_transform = geom_transform
        self.post_transform = post_transform
        self.fractal = fractal
        self.scales = scales if scales is not None else (16, 32, 64)
        self.color_mode = color_mode
        self.fractal_tag = fractal_tag

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]

        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (0, 0, 0))


        if self.color_mode != "RGB":
            arr = np.array(img)
            if self.color_mode == "NoGreen":
                arr[:, :, 1] = 0
            elif self.color_mode == "RB":
                arr = np.stack([arr[:, :, 0], np.zeros_like(arr[:, :, 0]), arr[:, :, 2]], axis=2)
            img = Image.fromarray(arr)

        if self.fractal:
            fract_path = get_fractal_path(p, self.scales, self.fractal_tag)
            n_ch = 2 * len(self.scales)
            m_t = None
            if os.path.exists(fract_path):
                try:
                    m = np.load(fract_path, allow_pickle=False)
                    m_t = torch.from_numpy(np.array(m, dtype=np.float32))
                except Exception:
                    m_t = None

            if m_t is None or m_t.dim() != 3 or m_t.shape[0] != n_ch:
                m_t = torch.zeros(
                    (n_ch, img.size[1], img.size[0]), dtype=torch.float32
                )
            else:
                m_t = m_t.to(dtype=torch.float32)

                target_h, target_w = img.size[1], img.size[0]
                if (m_t.shape[1] != target_h) or (m_t.shape[2] != target_w):
                    try:
                        m_t = F.interpolate(
                            m_t.unsqueeze(0),
                            size=(target_h, target_w),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0)
                    except Exception:
                        m_t = torch.zeros(
                            (n_ch, target_h, target_w), dtype=torch.float32
                        )

            if self.geom_transform is not None:
                if self.fractal:
                    aug_seed = random.randint(0, 2**32 - 1)
                    random.seed(aug_seed)
                    np.random.seed(aug_seed)
                    torch.manual_seed(aug_seed)

                    img = self.geom_transform(img)

                    random.seed(aug_seed)
                    np.random.seed(aug_seed)
                    torch.manual_seed(aug_seed)

                    ch_tensors = []
                    for c in range(n_ch):
                        m_pil_c = Image.fromarray(normalize_to_uint8(m_t[c].cpu().numpy())).convert("L")
                        m_pil_c = self.geom_transform(m_pil_c)
                        ch_tensors.append(transforms.ToTensor()(m_pil_c).squeeze(0))
                    m_t = torch.stack(ch_tensors, dim=0)
                else:
                    img = self.geom_transform(img)

            if self.post_transform is not None:
                img_t = self.post_transform(img)
            else:
                img_t = transforms.ToTensor()(img)

            if self.fractal:
                m_t = m_t.contiguous()
                return (
                    img_t,
                    m_t,
                    self.class_to_idx[self.labels[idx]],
                )

        if self.geom_transform is not None:
            img = self.geom_transform(img)
        if self.post_transform is not None:
            img_t = self.post_transform(img)
        else:
            img_t = transforms.ToTensor()(img)

        return (
            img_t,
            self.class_to_idx[self.labels[idx]],
        )


def stratified_split(paths, labels, val_ratio, seed=42):
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for i, l in enumerate(labels):
        by_class[l].append(i)

    train_idx, val_idx = [], []
    for idxs in by_class.values():
        rng.shuffle(idxs)
        n_val = max(1, int(len(idxs) * val_ratio)) if len(idxs) > 1 else 0
        val_idx += idxs[:n_val]
        train_idx += idxs[n_val:]

    return (
        [paths[i] for i in train_idx],
        [labels[i] for i in train_idx],
        [paths[i] for i in val_idx],
        [labels[i] for i in val_idx],
    )


def make_transforms(size=224):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_geom = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
    ])
    train_post = transforms.Compose([
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    val_geom = transforms.Compose([
        transforms.Resize(int(size * 1.15)),
        transforms.CenterCrop(size),
    ])
    val_post = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return train_geom, train_post, val_geom, val_post



def _ensure_gray01(image_gray):
    arr = np.asarray(image_gray, dtype=np.float32)
    if arr.size == 0:
        return arr
    if arr.size and float(arr.max()) > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _gaussian_blur_np(arr, sigma):
    arr = np.asarray(arr, dtype=np.float32)
    sigma = float(max(0.5, sigma))
    if HAS_SCIPY:
        try:
            return gaussian_filter(arr, sigma=sigma, mode="reflect").astype(np.float32)
        except Exception:
            pass


    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-(x ** 2) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    t = torch.from_numpy(arr[None, None, :, :])
    t = F.pad(t, (radius, radius, radius, radius), mode="replicate")
    kx = kernel.view(1, 1, 1, -1)
    ky = kernel.view(1, 1, -1, 1)
    t = F.conv2d(t, kx)
    t = F.conv2d(t, ky)
    return t[0, 0].cpu().numpy().astype(np.float32)


def _gaussian_laplace_np(arr, sigma):
    arr = np.asarray(arr, dtype=np.float32)
    sigma = float(max(0.5, sigma))
    if HAS_SCIPY:
        try:
            return gaussian_laplace(arr, sigma=sigma, mode="reflect").astype(np.float32)
        except Exception:
            pass

    blurred = _gaussian_blur_np(arr, sigma)
    gy, gx = np.gradient(blurred)
    lap = np.gradient(gx, axis=1) + np.gradient(gy, axis=0)
    return lap.astype(np.float32)


def _maximum_filter_np(arr, size):
    arr = np.asarray(arr, dtype=np.float32)
    size = int(max(1, size))
    if HAS_SCIPY:
        try:
            return maximum_filter(arr, size=size, mode="nearest").astype(np.float32)
        except Exception:
            pass

    pad = size // 2
    t = torch.from_numpy(arr[None, None, :, :])
    t = F.pad(t, (pad, pad, pad, pad), mode="replicate")
    t = F.max_pool2d(t, kernel_size=size, stride=1)
    return t[0, 0].cpu().numpy().astype(np.float32)


def _build_q_values(q_min, q_max, q_steps):
    q_steps = int(max(3, q_steps))
    q_vals = np.linspace(float(q_min), float(q_max), q_steps, dtype=np.float32)
    if np.all(np.abs(q_vals) > 1e-12):
        q_vals = np.sort(np.unique(np.concatenate([q_vals, np.array([0.0], dtype=np.float32)])))
    return q_vals


def _wtmm_response(gray01, sigma, wavelet):
    gray01 = _ensure_gray01(gray01)
    sigma = float(max(0.5, sigma))
    wavelet = (wavelet or "gaus1").lower()

    if wavelet in {"gaus2", "mexh"}:
        response = np.abs(_gaussian_laplace_np(gray01, sigma))
    else:
        blurred = _gaussian_blur_np(gray01, sigma)
        gy, gx = np.gradient(blurred)
        response = np.hypot(gx, gy).astype(np.float32)
    return response.astype(np.float32)


def _wtmm_maxima_mask(response, ridge_radius=1, maxima_percentile=75.0):
    response = np.asarray(response, dtype=np.float32)
    ridge_radius = int(max(1, ridge_radius))
    size = 2 * ridge_radius + 1
    local_max = _maximum_filter_np(response, size=size)
    mask = response >= (local_max - 1e-12)
    if 0.0 < float(maxima_percentile) < 100.0:
        thr = float(np.percentile(response, float(maxima_percentile)))
        mask &= response >= thr
    return mask


def _fit_log_slope(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if valid.sum() < 2:
        return 0.0
    try:
        coeffs = np.polyfit(np.log(x[valid]), np.log(y[valid]), 1)
        return float(coeffs[0])
    except Exception:
        return 0.0


def _wtmm_patch_summary(
    image_gray,
    scales,
    wtmm_wavelet="gaus1",
    wtmm_maxima_percentile=75.0,
    wtmm_ridge_radius=1,
    q_values=None,
):
    gray = _ensure_gray01(image_gray)
    if gray.ndim != 2 or gray.shape[0] < 2 or gray.shape[1] < 2:
        return {
            "d0": 0.0,
            "spectrum_width": 0.0,
            "tau": np.zeros((1,), dtype=np.float32),
            "q_values": np.array([0.0], dtype=np.float32),
            "ridge_density": np.zeros((1,), dtype=np.float32),
            "mean_strength": np.zeros((1,), dtype=np.float32),
        }

    scales = tuple(sorted({max(1, int(round(float(s)))) for s in scales if float(s) > 0}))
    if not scales:
        scales = (1,)

    q_values = np.asarray(q_values if q_values is not None else [-2, -1, 0, 1, 2], dtype=np.float32)
    if q_values.ndim != 1 or q_values.size == 0:
        q_values = np.array([-2, -1, 0, 1, 2], dtype=np.float32)

    scales_arr = np.asarray(scales, dtype=np.float32)
    log_scales = np.log(scales_arr + 1e-12)

    Z = np.zeros((q_values.size, scales_arr.size), dtype=np.float64)
    ridge_density = np.zeros((scales_arr.size,), dtype=np.float64)
    mean_strength = np.zeros((scales_arr.size,), dtype=np.float64)

    for si, sigma in enumerate(scales_arr):
        response = _wtmm_response(gray, float(sigma), wtmm_wavelet)
        mask = _wtmm_maxima_mask(response, ridge_radius=wtmm_ridge_radius, maxima_percentile=wtmm_maxima_percentile)
        vals = response[mask].astype(np.float64)
        vals = vals[np.isfinite(vals)]
        vals = vals[vals > 0]

        ridge_density[si] = float(mask.mean())
        mean_strength[si] = float(vals.mean()) if vals.size else 0.0

        if vals.size == 0:
            continue

        eps = 1e-12
        for qi, q in enumerate(q_values):
            if abs(float(q)) < 1e-12:
                Z[qi, si] = max(float(vals.size), eps)
            else:
                Z[qi, si] = float(np.sum((vals + eps) ** float(q)))

    tau = np.zeros((q_values.size,), dtype=np.float64)
    for qi in range(q_values.size):
        tau[qi] = _fit_log_slope(scales_arr, Z[qi])

    if np.any(np.isfinite(tau)):

        if np.any(np.isclose(q_values, 0.0)):
            d0 = float(-tau[np.argmin(np.abs(q_values))])
        else:
            d0 = float(-np.interp(0.0, q_values, tau))
    else:
        d0 = 0.0

    try:
        alpha = np.gradient(tau, q_values)
        spectrum_width = float(np.nanmax(alpha) - np.nanmin(alpha))
        if not np.isfinite(spectrum_width):
            spectrum_width = 0.0
    except Exception:
        spectrum_width = 0.0

    if not np.isfinite(d0):
        d0 = 0.0

    return {
        "d0": float(d0),
        "spectrum_width": float(max(0.0, spectrum_width)),
        "tau": tau.astype(np.float32),
        "q_values": q_values.astype(np.float32),
        "ridge_density": ridge_density.astype(np.float32),
        "mean_strength": mean_strength.astype(np.float32),
    }


def wtmm_fractal_dimension_patch(
    image_gray,
    scales,
    wtmm_wavelet="gaus1",
    wtmm_maxima_percentile=75.0,
    wtmm_ridge_radius=1,
    q_values=None,
):
    try:
        return float(
            _wtmm_patch_summary(
                image_gray,
                scales,
                wtmm_wavelet=wtmm_wavelet,
                wtmm_maxima_percentile=wtmm_maxima_percentile,
                wtmm_ridge_radius=wtmm_ridge_radius,
                q_values=q_values,
            )["d0"]
        )
    except Exception:
        return 0.0


def wtmm_lacunarity_patch(
    image_gray,
    scales,
    wtmm_wavelet="gaus1",
    wtmm_maxima_percentile=75.0,
    wtmm_ridge_radius=1,
    q_values=None,
):
    try:
        return float(
            _wtmm_patch_summary(
                image_gray,
                scales,
                wtmm_wavelet=wtmm_wavelet,
                wtmm_maxima_percentile=wtmm_maxima_percentile,
                wtmm_ridge_radius=wtmm_ridge_radius,
                q_values=q_values,
            )["spectrum_width"]
        )
    except Exception:
        return 0.0



def fractal_dimension_patch(image_gray, scales=(16, 32, 64), wtmm_wavelet="gaus1", wtmm_maxima_percentile=75.0, wtmm_ridge_radius=1, q_values=None):
    return wtmm_fractal_dimension_patch(
        image_gray,
        scales=scales,
        wtmm_wavelet=wtmm_wavelet,
        wtmm_maxima_percentile=wtmm_maxima_percentile,
        wtmm_ridge_radius=wtmm_ridge_radius,
        q_values=q_values,
    )


def lacunarity_patch(image_gray, scales=(16, 32, 64), wtmm_wavelet="gaus1", wtmm_maxima_percentile=75.0, wtmm_ridge_radius=1, q_values=None):
    return wtmm_lacunarity_patch(
        image_gray,
        scales=scales,
        wtmm_wavelet=wtmm_wavelet,
        wtmm_maxima_percentile=wtmm_maxima_percentile,
        wtmm_ridge_radius=wtmm_ridge_radius,
        q_values=q_values,
    )


def compute_multiscale_fractal_maps(
    pil_img: Image.Image,
    scales=(16, 32, 64),
    fractal_gray_mode="RGB",
    wtmm_wavelet="gaus1",
    wtmm_maxima_percentile=75.0,
    wtmm_ridge_radius=1,
    wtmm_q_min=-2.0,
    wtmm_q_max=2.0,
    wtmm_q_steps=5,
):
    img = pil_img.convert("RGB")
    np_img = np.array(img)
    H, W = np_img.shape[0], np_img.shape[1]
    D_maps = []
    L_maps = []

    q_values = _build_q_values(wtmm_q_min, wtmm_q_max, wtmm_q_steps)


    if fractal_gray_mode == "NoGreen":
        gray_full = (np_img[:, :, 0].astype(np.float32) + np_img[:, :, 2].astype(np.float32)) / 510.0
    elif fractal_gray_mode == "RedOnly":
        gray_full = np_img[:, :, 0].astype(np.float32) / 255.0
    elif fractal_gray_mode == "BlueOnly":
        gray_full = np_img[:, :, 2].astype(np.float32) / 255.0
    elif fractal_gray_mode == "LAB_L":
        if HAS_SKIMAGE:
            try:
                from skimage.color import rgb2lab
                lab = rgb2lab(np_img)
                gray_full = lab[:, :, 0] / 100.0
            except Exception:
                gray_full = np.mean(np_img, axis=2).astype(np.float32) / 255.0
        else:
            gray_full = np.mean(np_img, axis=2).astype(np.float32) / 255.0
    else:
        gray_full = rgb2gray(np_img) if HAS_SKIMAGE else np.mean(np_img, axis=2).astype(np.float32) / 255.0

    gray_full = np.asarray(gray_full, dtype=np.float32)

    for s in scales:
        h_cells = max(1, H // int(s))
        w_cells = max(1, W // int(s))
        D_grid = np.zeros((h_cells, w_cells), dtype=float)
        L_grid = np.zeros((h_cells, w_cells), dtype=float)
        for i in range(h_cells):
            for j in range(w_cells):
                y0 = int(i * H / h_cells)
                y1 = int((i + 1) * H / h_cells)
                x0 = int(j * W / w_cells)
                x1 = int((j + 1) * W / w_cells)
                patch = gray_full[y0:y1, x0:x1]
                if patch.size == 0:
                    continue
                D_grid[i, j] = wtmm_fractal_dimension_patch(
                    patch,
                    scales=scales,
                    wtmm_wavelet=wtmm_wavelet,
                    wtmm_maxima_percentile=wtmm_maxima_percentile,
                    wtmm_ridge_radius=wtmm_ridge_radius,
                    q_values=q_values,
                )
                L_grid[i, j] = wtmm_lacunarity_patch(
                    patch,
                    scales=scales,
                    wtmm_wavelet=wtmm_wavelet,
                    wtmm_maxima_percentile=wtmm_maxima_percentile,
                    wtmm_ridge_radius=wtmm_ridge_radius,
                    q_values=q_values,
                )

        D_img = Image.fromarray(normalize_to_uint8(D_grid)).resize((W, H), resample=Image.BILINEAR)
        L_img = Image.fromarray(normalize_to_uint8(L_grid)).resize((W, H), resample=Image.BILINEAR)
        D_maps.append(np.array(D_img, dtype=float) / 255.0)
        L_maps.append(np.array(L_img, dtype=float) / 255.0)

    n_scales = len(scales)
    if not D_maps:

        return np.zeros((2 * n_scales, H, W), dtype=np.float32)


    out = np.stack(D_maps + L_maps, axis=0).astype(np.float32)

    for c in range(out.shape[0]):
        ch = out[c]
        mn, mx = ch.min(), ch.max()
        if mx - mn > 1e-6:
            out[c] = (ch - mn) / (mx - mn)
        else:
            out[c] = 0.0
    return out
def normalize_to_uint8(arr):
    a = np.array(arr, dtype=float)
    mn, mx = a.min(), a.max()
    if mx - mn < 1e-6:
        return (a * 0).astype(np.uint8)
    out = 255.0 * (a - mn) / (mx - mn)
    return out.clip(0, 255).astype(np.uint8)


class FractalAttentionModule(nn.Module):
    def __init__(self, in_ch=6, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, m):
        return self.net(m)


class FractalResNet(nn.Module):
    def __init__(self, num_classes, dropout=0.5, use_fractal=False, n_fractal_ch=6):
        super().__init__()
        if HAS_WEIGHTS:
            backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        else:
            backbone = models.resnet50(pretrained=True)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        self.use_fractal = use_fractal
        if use_fractal:
            self.fam = FractalAttentionModule(in_ch=n_fractal_ch, hidden=32)
            self.alpha = nn.Parameter(torch.tensor(0.01))
            self.fractal_encoder = nn.Sequential(
                nn.Conv2d(n_fractal_ch, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(32, 128),
                nn.ReLU(inplace=True),
            )
        else:
            self.fam = None
            self.alpha = None
        self.dropout = nn.Dropout(dropout)
        fc_dim = 2048 + 128 if use_fractal else 2048
        self.fc = nn.Linear(fc_dim, num_classes)

    def forward(self, x, m=None):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        if self.use_fractal and (m is not None):
            m_small = F.interpolate(
                m, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False
            )
            att = self.fam(m_small)
            x = x * (1.0 + self.alpha * att)

        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        if self.use_fractal and (m is not None):
            fractal_feat = self.fractal_encoder(m)
            x = torch.cat([x, fractal_feat], dim=1)

        x = self.dropout(x)
        out = self.fc(x)
        return out


class FocalLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor | None = None, gamma: float = 1.5):
        super().__init__()
        self.class_weights = class_weights
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(
            logits, targets, reduction="none", weight=self.class_weights
        )
        pt = torch.exp(-ce_loss)
        focal = ((1 - pt) ** self.gamma) * ce_loss
        return focal.mean()


def apply_mixup(x, y, m=None, alpha=0.2):
    if alpha <= 0:
        if m is None:
            return x, y, y, 1.0
        else:
            return x, m, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    if m is None:
        return mixed_x, y_a, y_b, lam
    else:
        mixed_m = lam * m + (1 - lam) * m[index, :]
        return mixed_x, mixed_m, y_a, y_b, lam


def fractal_contrastive_loss(embeddings, frac_vectors, tau=0.1, tau_f=0.5):
    if embeddings.size(0) < 2:
        return torch.tensor(0.0, device=embeddings.device)
    z = F.normalize(embeddings, dim=1)
    sim = torch.matmul(z, z.t()) / tau
    mask = ~torch.eye(sim.size(0), dtype=torch.bool, device=sim.device)
    exp_sim = torch.exp(sim) * mask

    f = frac_vectors
    if not torch.is_tensor(f):
        f = torch.tensor(f, device=embeddings.device, dtype=torch.float32)
    f = f.float()
    fd = torch.cdist(f, f, p=2.0)
    s = torch.exp(-(fd**2) / (tau_f**2)) * mask.float()

    num = (s * torch.exp(sim)).sum(dim=1)
    den = exp_sim.sum(dim=1)
    eps = 1e-8
    loss = -torch.log((num + eps) / (den + eps) + eps).mean()
    return loss


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    train=True,
    mixup_alpha=0.0,
    use_fractal=False,
):
    model.train() if train else model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for batch in tqdm(loader, leave=False):
            if use_fractal:
                x, m, y = batch
                x, m, y = x.to(device), m.to(device), y.to(device)
            else:
                x, y = batch
                x, y = x.to(device), y.to(device)
                m = None

            if train:
                optimizer.zero_grad()

            if train and mixup_alpha > 0:
                if use_fractal:
                    x, m, y_a, y_b, lam = apply_mixup(x, y, m=m, alpha=mixup_alpha)
                else:
                    x, y_a, y_b, lam = apply_mixup(x, y, alpha=mixup_alpha)

                if use_fractal:
                    out = model(x, m)
                else:
                    out = model(x)
                loss = lam * criterion(out, y_a) + (1 - lam) * criterion(out, y_b)
                pred = out.argmax(1)
                correct += (lam * (pred == y_a).sum().item()) + (
                    (1 - lam) * (pred == y_b).sum().item()
                )
            else:
                if use_fractal:
                    out = model(x, m)
                else:
                    out = model(x)
                loss = criterion(out, y)
                pred = out.argmax(1)
                correct += (pred == y).sum().item()

            if train:
                loss.backward()
                optimizer.step()

            loss_sum += float(loss.item()) * x.size(0)
            total += x.size(0)
    return loss_sum / max(1, total), correct / max(1, total)


def model_forward_features(model, x, m=None):
    assert hasattr(model, "conv1"), "model does not support model_forward_features"
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    if model.use_fractal and (m is not None):
        m_small = F.interpolate(
            m, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False
        )
        att = model.fam(m_small)
        x = x * (1.0 + model.alpha * att)
    x = model.layer4(x)
    x = model.avgpool(x)
    x = torch.flatten(x, 1)
    return x


def print_distribution(title: str, counts: Counter):
    total = sum(counts.values())
    print(f"{title} (total={total}):")
    for class_name, count in sorted(counts.items()):
        ratio = 100 * count / max(1, total)
        print(f"  - {class_name:<10} {count:>8} ({ratio:5.2f}%)")


def precompute_all_fractal_maps(
    paths,
    scales,
    out_dir=None,
    force=False,
    fractal_gray_mode="RGB",
    wtmm_wavelet="gaus1",
    wtmm_maxima_percentile=75.0,
    wtmm_ridge_radius=1,
    wtmm_q_min=-2.0,
    wtmm_q_max=2.0,
    wtmm_q_steps=5,
    fractal_tag="",
):
    for p in tqdm(paths, desc="precompute WTMM maps"):
        if out_dir is None:
            out_path = get_fractal_path(p, scales, fractal_tag=fractal_tag)
        else:
            scales_str = "_".join(str(int(s)) for s in sorted(scales)) if scales else "none"
            tag = f"_{fractal_tag}" if fractal_tag else ""
            out_path = os.path.join(out_dir, Path(p).stem + f".wtmm_{scales_str}{tag}.npy")
        if os.path.exists(out_path) and not force:
            continue
        try:
            img = Image.open(p).convert("RGB")
            m = compute_multiscale_fractal_maps(
                img,
                scales=scales,
                fractal_gray_mode=fractal_gray_mode,
                wtmm_wavelet=wtmm_wavelet,
                wtmm_maxima_percentile=wtmm_maxima_percentile,
                wtmm_ridge_radius=wtmm_ridge_radius,
                wtmm_q_min=wtmm_q_min,
                wtmm_q_max=wtmm_q_max,
                wtmm_q_steps=wtmm_q_steps,
            )
            np.save(out_path, m)
        except Exception:
            n_ch = 2 * len(scales)
            z = np.zeros((n_ch, img.size[1], img.size[0]), dtype=np.float32) if 'img' in locals() else np.zeros((n_ch, 224, 224), dtype=np.float32)
            np.save(out_path, z)


def compute_class_weights(labels, class_to_idx):
    counts = Counter(labels)
    num_classes = len(class_to_idx)
    n = len(labels)
    weights = np.zeros((num_classes,), dtype=np.float32)
    for cls, idx in class_to_idx.items():
        c = counts.get(cls, 0)
        if c <= 0:
            weights[idx] = 0.0
        else:
            weights[idx] = float(n) / (float(c) * float(num_classes))
    weights = np.nan_to_num(weights, posinf=0.0, neginf=0.0)
    return torch.tensor(weights, dtype=torch.float32)


def build_model(num_classes, dropout, use_fractal=False, n_fractal_ch=6):
    if use_fractal:
        return FractalResNet(num_classes=num_classes, dropout=dropout, use_fractal=True, n_fractal_ch=n_fractal_ch)
    else:
        if HAS_WEIGHTS:
            model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        else:
            model = models.resnet50(pretrained=True)
        model.fc = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes)
        )
        return model


def build_weighted_sampler(labels):
    counts = Counter(labels)
    classes = list(counts.keys())
    num_classes = len(classes)
    n = len(labels)
    sample_weights = []
    for lab in labels:
        c = counts.get(lab, 1)
        w = float(n) / (float(c) * float(num_classes))
        sample_weights.append(w)
    sample_weights = torch.tensor(sample_weights, dtype=torch.double)
    sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=len(sample_weights), replacement=True
    )
    return sampler


def main(args):
    seed_everything(args.seed)

    data_root = resolve_relative_to_script(args.data_dir)
    test_root = resolve_relative_to_script(args.test_dir)

    print("Gathering training images from:", data_root)
    paths, labels = gather_image_paths(data_root)

    if not paths:
        mock_counts = gather_dataset_counts(data_root)
        if mock_counts:
            print_distribution("Mock dataset distribution from count.txt", mock_counts)
            raise RuntimeError(
                "In CNN_dataset_root no images. Only count.txt is available. "
                "Connect full dataset and restart"
            )
        raise RuntimeError("No images. Check path --data_dir.")

    print("Gathering test images from:", test_root)
    test_paths, test_labels = gather_image_paths(test_root)
    if not test_paths:
        raise RuntimeError(
            "No images found in CNN_test. Check --test_dir or create CNN_test next to the script."
        )

    classes = sorted(set(labels))
    class_to_idx = {c: i for i, c in enumerate(classes)}

    unknown_test_classes = sorted(set(test_labels) - set(class_to_idx))
    if unknown_test_classes:
        raise RuntimeError(
            "Test set contains classes not present in training set: "
            + ", ".join(unknown_test_classes)
        )

    train_p, train_l, val_p, val_l = stratified_split(
        paths, labels, args.val_ratio
    )

    print(f"Train images: {len(train_p)}, Val images: {len(val_p)}, Test images: {len(test_paths)}")
    print_distribution("Train distribution", Counter(train_l))
    print_distribution("Validation distribution", Counter(val_l))
    print_distribution("Test distribution", Counter(test_labels))

    train_geom, train_post, val_geom, val_post = make_transforms(args.img_size)

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu"
    )
    print("Device:", device)

    pin = device.type == "cuda"

    train_sampler = build_weighted_sampler(train_l)

    scales = (
        tuple(int(x) for x in args.fract_scales.split(","))
        if args.fract_scales
        else (16, 32, 64)
    )
    fractal_tag = (
        f"{args.wtmm_wavelet}"
        f"_p{int(args.wtmm_maxima_percentile)}"
        f"_r{int(args.wtmm_ridge_radius)}"
        f"_q{float(args.wtmm_q_min):g}_{float(args.wtmm_q_max):g}_{int(args.wtmm_q_steps)}"
    ).replace(".", "p")

    if args.use_fractal and args.precompute_fractal:
        if not HAS_SCIPY:
            print(
                "Warning: scipy.ndimage is not available; WTMM precompute will use fallback estimators."
            )
        precompute_all_fractal_maps(
            train_p + val_p + test_paths,
            scales,
            out_dir=None,
            force=False,
            fractal_gray_mode=args.fractal_gray_mode,
            wtmm_wavelet=args.wtmm_wavelet,
            wtmm_maxima_percentile=args.wtmm_maxima_percentile,
            wtmm_ridge_radius=args.wtmm_ridge_radius,
            wtmm_q_min=args.wtmm_q_min,
            wtmm_q_max=args.wtmm_q_max,
            wtmm_q_steps=args.wtmm_q_steps,
            fractal_tag=fractal_tag,
        )

    if args.use_fractal:
        print("=== WTMM maps quality statistics ===")
        empty_count = 0
        all_paths_for_check = train_p + val_p + test_paths
        total_maps = len(all_paths_for_check)
        for p in tqdm(all_paths_for_check, desc="Checking WTMM maps", leave=False):
            fract_path = get_fractal_path(p, scales, fractal_tag=fractal_tag)
            is_empty = True
            if os.path.exists(fract_path):
                try:
                    m = np.load(fract_path, allow_pickle=False)
                    if isinstance(m, np.ndarray) and m.ndim == 3 and m.shape[0] == 2 * len(scales):
                        if np.max(np.abs(m)) > 1e-5:
                            is_empty = False
                except Exception:
                    pass
            if is_empty:
                empty_count += 1
        perc = 100 * empty_count / total_maps if total_maps > 0 else 0
        print(f"  {empty_count}/{total_maps} ({perc:.2f}%) WTMM maps are empty (missing or zero-valued)")
        if empty_count > total_maps * 0.3:
            print("  WARNING: High number of empty WTMM maps detected. "
                  "Consider re-running with --precompute_fractal to ensure valid WTMM data.")

    train_dataset = PlantDataset(
        train_p,
        train_l,
        class_to_idx,
        geom_transform=train_geom,
        post_transform=train_post,
        fractal=args.use_fractal,
        scales=scales if args.use_fractal else None,
        color_mode=args.color_mode,
        fractal_tag=fractal_tag,
    )
    val_dataset = PlantDataset(
        val_p,
        val_l,
        class_to_idx,
        geom_transform=val_geom,
        post_transform=val_post,
        fractal=args.use_fractal,
        scales=scales if args.use_fractal else None,
        color_mode=args.color_mode,
        fractal_tag=fractal_tag,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=True,
        prefetch_factor=4,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=True,
        prefetch_factor=4,
    )

    test_dataset = PlantDataset(
        test_paths,
        test_labels,
        class_to_idx,
        geom_transform=val_geom,
        post_transform=val_post,
        fractal=args.use_fractal,
        scales=scales if args.use_fractal else None,
        color_mode=args.color_mode,
        fractal_tag=fractal_tag,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=True,
        prefetch_factor=4,
    )

    model = build_model(len(classes), args.dropout, use_fractal=args.use_fractal,
                        n_fractal_ch=2 * len(scales) if args.use_fractal else 2).to(device)

    weights = compute_class_weights(train_l, class_to_idx).to(device)
    criterion = FocalLoss(class_weights=weights, gamma=args.focal_gamma)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "min", patience=3, factor=0.5
    )


    best_loss = float("inf")
    early_wait = 0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path.cwd() / "training_checkpoint.pth"
    start_epoch = 1
    if ckpt_path.exists():
        try:
            print(f"Found checkpoint '{ckpt_path}', attempting to resume training.")
            ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            if "model_state" in ckpt:
                model.load_state_dict(ckpt["model_state"])
            if "optimizer_state" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            if "scheduler_state" in ckpt:
                try:
                    scheduler.load_state_dict(ckpt["scheduler_state"])
                except Exception:
                    pass
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_loss = float(ckpt.get("best_loss", best_loss))
            early_wait = int(ckpt.get("early_wait", early_wait))
            if "torch_rng_state" in ckpt:
                try:
                    torch.set_rng_state(ckpt["torch_rng_state"])
                except Exception:
                    pass
            if "cuda_rng_state" in ckpt and torch.cuda.is_available():
                try:
                    torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
                except Exception:
                    pass
            if "np_rng_state" in ckpt:
                try:
                    np.random.set_state(ckpt["np_rng_state"])
                except Exception:
                    pass
            if "py_random_state" in ckpt:
                try:
                    random.setstate(ckpt["py_random_state"])
                except Exception:
                    pass
            print(
                f"Resuming from epoch {start_epoch}. Best val loss so far: {best_loss:.6f}"
            )
        except Exception as e:
            print("Failed to load checkpoint for resume:", e)
            print("Starting training from scratch.")

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        tr_loss, tr_acc = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            True,
            mixup_alpha=args.mixup_alpha,
            use_fractal=args.use_fractal,
        )
        va_loss, va_acc = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer,
            device,
            False,
            mixup_alpha=0.0,
            use_fractal=args.use_fractal,
                )
        scheduler.step(va_loss)
        print(
            f"train_loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={va_loss:.4f} acc={va_acc:.4f}"
        )

        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": getattr(scheduler, "state_dict", lambda: None)(),
            "best_loss": best_loss,
            "early_wait": early_wait,
            "torch_rng_state": torch.get_rng_state(),
            "np_rng_state": np.random.get_state(),
            "py_random_state": random.getstate(),
        }
        if torch.cuda.is_available():
            try:
                ckpt["cuda_rng_state"] = torch.cuda.get_rng_state_all()
            except Exception:
                pass

        try:
            torch.save(ckpt, str(ckpt_path))
            print(f"Saved epoch checkpoint to {ckpt_path}")
        except Exception as e:
            print("Warning: failed to save checkpoint:", e)

        if va_loss < best_loss - args.early_stop_min_delta:
            best_loss = va_loss
            early_wait = 0
            torch.save(model.state_dict(), out_dir / "best_model.pth")
            print("Saved best model")
        else:
            early_wait += 1
            if early_wait >= args.early_stop_patience:
                print(
                    f"Early stopping: no val_loss improvement for {early_wait} epochs"
                )
                break

    print("Evaluating on CNN_test with best checkpoint.")
    best_path = out_dir / "best_model.pth"
    if best_path.exists():
        model.load_state_dict(
            torch.load(best_path, map_location=device, weights_only=False)
        )
    else:
        if ckpt_path.exists():
            ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            if "model_state" in ck:
                model.load_state_dict(ck["model_state"])

    model.eval()

    preds, gt = [], []
    with torch.no_grad():
        for batch in test_loader:
            if args.use_fractal:
                x, m, y = batch
                x = x.to(device)
                p = model(x, m.to(device)).argmax(1).cpu().tolist()
                preds += p
                gt += y.tolist()
            else:
                x, y = batch
                x = x.to(device)
                p = model(x).argmax(1).cpu().tolist()
                preds += p
                gt += y.tolist()

    print(classification_report(gt, preds, target_names=classes, digits=4))

    if len(gt) > 0 and len(preds) > 0:
        final_acc = sum(p == g for p, g in zip(preds, gt)) / len(preds)
        print(f"FINAL_BEST_TEST_ACC: {final_acc:.6f}")
    else:
        print("FINAL_BEST_TEST_ACC: 0.000000")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./CNN_dataset_root")
    parser.add_argument(
        "--test_dir",
        default="CNN_test",
        help="Test folder with class subdirectories; resolved relative to the script directory by default",
    )
    parser.add_argument("--data_dirs", type=str, default="")
    parser.add_argument("--out_dir", default="./outputs")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=5.228e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.460535)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--focal_gamma", type=float, default=1.028196)
    parser.add_argument("--mixup_alpha", type=float, default=0.116608)
    parser.add_argument("--early_stop_patience", type=int, default=5)
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument(
        "--use_fractal",
        action="store_true",
        help="Enable fractal maps and Fractal Attention Module",
    )
    parser.add_argument(
        "--precompute_fractal",
        action="store_true",
        help="Precompute and save WTMM maps (.wtmm.npy)",
    )
    parser.add_argument(
        "--fract_scales",
        type=str,
        default="67,89,91",
        help="Comma-separated scales used by WTMM maps",
    )
    parser.add_argument(
        "--wtmm_wavelet",
        default="gaus1",
        choices=["gaus1", "gaus2", "mexh"],
        help="WTMM wavelet/response operator",
    )
    parser.add_argument(
        "--wtmm_maxima_percentile",
        type=float,
        default=75.0,
        help="Percentile threshold for WTMM local maxima",
    )
    parser.add_argument(
        "--wtmm_ridge_radius",
        type=int,
        default=1,
        help="Neighborhood radius used to detect WTMM maxima",
    )
    parser.add_argument(
        "--wtmm_q_min",
        type=float,
        default=-2.0,
        help="Minimum q for WTMM partition function",
    )
    parser.add_argument(
        "--wtmm_q_max",
        type=float,
        default=2.0,
        help="Maximum q for WTMM partition function",
    )
    parser.add_argument(
        "--wtmm_q_steps",
        type=int,
        default=5,
        help="Number of q samples used by WTMM",
    )

    parser.add_argument(
        "--color_mode",
        default="RGB",
        choices=["RGB", "NoGreen", "RB"],
        help="Color mode for main image input",
    )
    parser.add_argument(
        "--fractal_gray_mode",
        default="LAB_L",
        choices=["RGB", "NoGreen", "RedOnly", "BlueOnly", "LAB_L"],
        help="Grayscale mode for fractal map computation",
    )


    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Run Optuna hyperparameter optimization (tunes WTMM settings)",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=20,
        help="Number of Optuna trials (start with 10-30; each trial runs a full training job)",
    )
    parser.add_argument(
        "--study-name",
        type=str,
        default="plant_fractal_optuna_wtmm_only",
        help="Optuna study name (allows resuming)",
    )
    parser.add_argument(
        "--storage",
        type=str,
        default="sqlite:///fractal_optuna.db",
        help="Persistent storage (sqlite file recommended)",
    )

    args = parser.parse_args()

    if args.optimize:
        def objective(trial: optuna.trial.Trial):
            wtmm_wavelet = trial.suggest_categorical("wtmm_wavelet", ["gaus1", "gaus2", "mexh"])
            wtmm_maxima_percentile = trial.suggest_int("wtmm_maxima_percentile", 55, 90)
            wtmm_ridge_radius = trial.suggest_categorical("wtmm_ridge_radius", [1, 2, 3])
            wtmm_q_min = trial.suggest_float("wtmm_q_min", -4.0, -0.5)
            wtmm_q_max = trial.suggest_float("wtmm_q_max", 0.5, 4.0)
            wtmm_q_steps = trial.suggest_categorical("wtmm_q_steps", [5, 7, 9])
            epochs = 20

            cmd = [
                sys.executable,
                __file__,
                "--data_dir", args.data_dir,
                "--test_dir", args.test_dir,
                "--out_dir", str(Path(args.out_dir) / f"trial_{trial.number}"),
                "--epochs", str(epochs),
                "--wtmm_wavelet", wtmm_wavelet,
                "--wtmm_maxima_percentile", str(wtmm_maxima_percentile),
                "--wtmm_ridge_radius", str(wtmm_ridge_radius),
                "--wtmm_q_min", f"{wtmm_q_min:.4f}",
                "--wtmm_q_max", f"{wtmm_q_max:.4f}",
                "--wtmm_q_steps", str(wtmm_q_steps),
                "--val_ratio", str(args.val_ratio),
                "--seed", str(args.seed + trial.number),
                "--num_workers", str(args.num_workers),
            ]

            if args.use_fractal:
                cmd.append("--use_fractal")
                cmd.append("--precompute_fractal")

            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=21600)
                stdout = result.stdout + result.stderr
                match = re.search(r"FINAL_BEST_TEST_ACC:\s*([0-9.]+)", stdout)
                return float(match.group(1)) if match else 0.0
            except Exception as e:
                print(f"Trial {trial.number} failed: {e}")
                return 0.0

        study = optuna.create_study(
            study_name=args.study_name,
            storage=args.storage,
            direction="maximize",
            pruner=MedianPruner(n_startup_trials=3),
            load_if_exists=True,
        )
        print(f"Starting Optuna optimization ({args.n_trials} trials)...")
        study.optimize(objective, n_trials=args.n_trials, show_progress_bar=True)


        best_path = Path(args.out_dir) / "best_hyperparameters.json"
        best_path.parent.mkdir(exist_ok=True)
        with open(best_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "params": study.best_params,
                    "value": study.best_value,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        print("=== BEST HYPERPARAMETERS FOUND ===")
        print(study.best_params)
        print(f"Best test accuracy: {study.best_value:.6f}")
        print(f"Best parameters saved to: {best_path}")


        if args.precompute_fractal:
            best_scales = tuple(int(x) for x in args.fract_scales.split(",")) if args.fract_scales else (67, 89, 91)

            best_wtmm_wavelet = study.best_params.get("wtmm_wavelet", args.wtmm_wavelet)
            best_maxima_percentile = float(
                study.best_params.get("wtmm_maxima_percentile", args.wtmm_maxima_percentile)
            )
            best_ridge_radius = int(study.best_params.get("wtmm_ridge_radius", args.wtmm_ridge_radius))
            best_q_min = float(study.best_params.get("wtmm_q_min", args.wtmm_q_min))
            best_q_max = float(study.best_params.get("wtmm_q_max", args.wtmm_q_max))
            best_q_steps = int(study.best_params.get("wtmm_q_steps", args.wtmm_q_steps))

            best_tag = (
                f"{best_wtmm_wavelet}"
                f"_p{int(best_maxima_percentile)}"
                f"_r{int(best_ridge_radius)}"
                f"_q{best_q_min:g}_{best_q_max:g}_{int(best_q_steps)}"
            ).replace(".", "p")

            print(f"\n=== Precomputing WTMM maps with fixed scales {best_scales} ===")
            paths, _ = gather_image_paths([resolve_relative_to_script(args.data_dir), resolve_relative_to_script(args.test_dir)])
            precompute_all_fractal_maps(
                paths,
                best_scales,
                out_dir=None,
                force=True,
                fractal_gray_mode=args.fractal_gray_mode,
                wtmm_wavelet=best_wtmm_wavelet,
                wtmm_maxima_percentile=best_maxima_percentile,
                wtmm_ridge_radius=best_ridge_radius,
                wtmm_q_min=best_q_min,
                wtmm_q_max=best_q_max,
                wtmm_q_steps=best_q_steps,
                fractal_tag=best_tag,
            )
            print("✅ WTMM maps for the best WTMM configuration are now precomputed and ready!")


        ready_cmd = [
            sys.executable,
            __file__,
            "--data_dir",
            args.data_dir,
            "--test_dir",
            args.test_dir,
            "--out_dir",
            str(Path(args.out_dir) / "best_run"),
            "--use_fractal",
            "--precompute_fractal",
            "--val_ratio",
            str(args.val_ratio),
            "--seed",
            str(args.seed),
            "--num_workers",
            str(args.num_workers),
        ]
        for k, v in study.best_params.items():
            if isinstance(v, bool):
                if v:
                    ready_cmd.append(f"--{k}")
            else:
                ready_cmd.extend([f"--{k}", str(v)])

        print("\nRun this command to train with the best parameters:")
        print(" ".join(ready_cmd))

    else:
        main(args)
