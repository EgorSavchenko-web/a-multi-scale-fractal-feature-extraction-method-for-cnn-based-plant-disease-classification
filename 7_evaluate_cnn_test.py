import argparse
import csv
import math
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import models

try:
    from torchvision.models import ResNet50_Weights

    HAS_WEIGHTS = True
except Exception:
    HAS_WEIGHTS = False

try:
    from skimage.color import rgb2gray

    HAS_SKIMAGE = True
except Exception:
    HAS_SKIMAGE = False

try:
    from scipy.ndimage import gaussian_filter, gaussian_laplace, maximum_filter

    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
_BILINEAR = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_torch(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def strip_module_prefix(state_dict: dict) -> dict:
    if not isinstance(state_dict, dict):
        return state_dict
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k[len("module.") :]: v for k, v in state_dict.items()}


def gather_image_paths(root):
    root = Path(root)
    paths, labels = [], []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXT:
            paths.append(str(p))
            labels.append(p.parent.name)
    return paths, labels


def normalize_to_uint8(arr):
    a = np.asarray(arr, dtype=np.float32)
    mn, mx = float(np.min(a)), float(np.max(a))
    if mx - mn < 1e-12:
        return np.zeros_like(a, dtype=np.uint8)
    out = 255.0 * (a - mn) / (mx - mn)
    return np.clip(out, 0, 255).astype(np.uint8)


def resize_shorter_side(img: Image.Image, target_size: int):
    w, h = img.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (target_size, target_size), (0, 0, 0))
    if w < h:
        new_w = target_size
        new_h = max(1, int(round(h * target_size / w)))
    else:
        new_h = target_size
        new_w = max(1, int(round(w * target_size / h)))
    return img.resize((new_w, new_h), resample=_BILINEAR)


def center_crop(img: Image.Image, size: int):
    w, h = img.size
    if w < size or h < size:
        new_img = Image.new("RGB", (size, size), (0, 0, 0))
        paste_x = max(0, (size - w) // 2)
        paste_y = max(0, (size - h) // 2)
        new_img.paste(img, (paste_x, paste_y))
        return new_img
    left = max(0, (w - size) // 2)
    top = max(0, (h - size) // 2)
    return img.crop((left, top, left + size, top + size))


class ValTransform:
    def __init__(self, size=224):
        self.size = int(size)
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __call__(self, img: Image.Image):
        img = img.convert("RGB")
        img = resize_shorter_side(img, int(self.size * 1.15))
        img = center_crop(img, self.size)
        x = torch.from_numpy(np.transpose(np.array(img, dtype=np.float32) / 255.0, (2, 0, 1)))
        return (x - self.mean) / self.std



def _ensure_gray01(image_gray):
    arr = np.asarray(image_gray, dtype=np.float32)
    if arr.size == 0:
        return arr
    if float(arr.max()) > 1.5:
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
        return np.abs(_gaussian_laplace_np(gray01, sigma)).astype(np.float32)
    blurred = _gaussian_blur_np(gray01, sigma)
    gy, gx = np.gradient(blurred)
    return np.hypot(gx, gy).astype(np.float32)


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

    return {
        "d0": float(d0) if np.isfinite(d0) else 0.0,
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
        s = int(s)
        h_cells = max(1, H // s)
        w_cells = max(1, W // s)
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

        D_img = Image.fromarray(normalize_to_uint8(D_grid)).resize((W, H), resample=_BILINEAR)
        L_img = Image.fromarray(normalize_to_uint8(L_grid)).resize((W, H), resample=_BILINEAR)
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


def get_fractal_tag(wtmm_wavelet, wtmm_maxima_percentile, wtmm_ridge_radius, wtmm_q_min, wtmm_q_max, wtmm_q_steps):
    return (
        f"{wtmm_wavelet}"
        f"_p{int(wtmm_maxima_percentile)}"
        f"_r{int(wtmm_ridge_radius)}"
        f"_q{float(wtmm_q_min):g}_{float(wtmm_q_max):g}_{int(wtmm_q_steps)}"
    ).replace(".", "p")


def get_fractal_path(image_path: str, scales: tuple, fractal_tag: str = "") -> str:
    scales_str = "_".join(str(int(s)) for s in sorted(scales)) if scales else "none"
    tag = f"_{fractal_tag}" if fractal_tag else ""
    return image_path + f".wtmm_{scales_str}{tag}.npy"


def expected_fractal_channels(scales) -> int:
    return 2 * len(tuple(scales))


def load_or_compute_fractal_map(
    img_path: str,
    scales,
    fractal_gray_mode,
    wtmm_wavelet,
    wtmm_maxima_percentile,
    wtmm_ridge_radius,
    wtmm_q_min,
    wtmm_q_max,
    wtmm_q_steps,
    cache=True,
):
    scales = tuple(int(s) for s in scales)
    fractal_tag = get_fractal_tag(wtmm_wavelet, wtmm_maxima_percentile, wtmm_ridge_radius, wtmm_q_min, wtmm_q_max, wtmm_q_steps)
    cache_path = get_fractal_path(img_path, scales, fractal_tag=fractal_tag)
    n_ch = expected_fractal_channels(scales)

    if cache and os.path.exists(cache_path):
        try:
            m = np.load(cache_path, allow_pickle=False)
            m = np.asarray(m, dtype=np.float32)
            if m.ndim == 2:
                m = np.stack([m, m], axis=0)
            elif m.ndim == 3 and m.shape[0] != n_ch and m.shape[-1] == n_ch:
                m = np.transpose(m, (2, 0, 1))
            elif m.ndim == 3 and m.shape[0] != n_ch:
                if m.shape[0] > n_ch:
                    m = m[:n_ch]
                else:
                    pad = np.zeros((n_ch - m.shape[0], m.shape[1], m.shape[2]), dtype=np.float32)
                    m = np.concatenate([m, pad], axis=0)
            return torch.from_numpy(m.astype(np.float32))
        except Exception:
            pass

    img = Image.open(img_path).convert("RGB")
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
    if cache:
        try:
            np.save(cache_path, m)
        except Exception:
            pass
    return torch.from_numpy(m.astype(np.float32))


class TestPlantDataset(Dataset):
    def __init__(
        self,
        root,
        class_names,
        transform=None,
        use_fractal=False,
        fractal_scales=(16, 32, 64),
        fractal_gray_mode="RGB",
        wtmm_wavelet="gaus1",
        wtmm_maxima_percentile=75.0,
        wtmm_ridge_radius=1,
        wtmm_q_min=-2.0,
        wtmm_q_max=2.0,
        wtmm_q_steps=5,
        color_mode="RGB",
        cache_fractal=True,
    ):
        self.root = Path(root)
        self.class_names = list(class_names)
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        self.transform = transform
        self.use_fractal = use_fractal
        self.fractal_scales = tuple(int(s) for s in fractal_scales)
        self.fractal_gray_mode = fractal_gray_mode
        self.wtmm_wavelet = wtmm_wavelet
        self.wtmm_maxima_percentile = wtmm_maxima_percentile
        self.wtmm_ridge_radius = wtmm_ridge_radius
        self.wtmm_q_min = wtmm_q_min
        self.wtmm_q_max = wtmm_q_max
        self.wtmm_q_steps = wtmm_q_steps
        self.color_mode = color_mode
        self.cache_fractal = cache_fractal

        self.items = []
        for cls in self.class_names:
            cls_dir = self.root / cls
            if not cls_dir.exists():
                continue
            for p in cls_dir.rglob("*"):
                if p.is_file() and p.suffix.lower() in ALLOWED_EXT:
                    self.items.append((str(p), cls))

        if not self.items:
            raise RuntimeError(f"No images found under: {self.root}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label_name = self.items[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (0, 0, 0))

        if self.color_mode != "RGB":
            arr = np.array(img)
            if self.color_mode == "NoGreen":
                arr[:, :, 1] = 0
            elif self.color_mode == "RB":
                arr = np.stack([arr[:, :, 0], np.zeros_like(arr[:, :, 0]), arr[:, :, 2]], axis=2)
            img = Image.fromarray(arr)

        x = self.transform(img) if self.transform else torch.from_numpy(
            np.transpose(np.array(img, dtype=np.float32) / 255.0, (2, 0, 1))
        )
        y = self.class_to_idx[label_name]

        if self.use_fractal:
            m = load_or_compute_fractal_map(
                path,
                scales=self.fractal_scales,
                fractal_gray_mode=self.fractal_gray_mode,
                wtmm_wavelet=self.wtmm_wavelet,
                wtmm_maxima_percentile=self.wtmm_maxima_percentile,
                wtmm_ridge_radius=self.wtmm_ridge_radius,
                wtmm_q_min=self.wtmm_q_min,
                wtmm_q_max=self.wtmm_q_max,
                wtmm_q_steps=self.wtmm_q_steps,
                cache=self.cache_fractal,
            )
            if m.shape[1:] != x.shape[1:]:
                m = F.interpolate(
                    m.unsqueeze(0),
                    size=(x.shape[1], x.shape[2]),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            return x, m.contiguous(), y, path

        return x, y, path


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
            backbone = models.resnet50(pretrained=False)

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
        self.n_fractal_ch = n_fractal_ch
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
            m_small = F.interpolate(m, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
            att = self.fam(m_small)
            x = x * (1.0 + self.alpha * att)

        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        if self.use_fractal and (m is not None):
            fractal_feat = self.fractal_encoder(m)
            x = torch.cat([x, fractal_feat], dim=1)

        x = self.dropout(x)
        return self.fc(x)


def build_standard_resnet50(num_classes, dropout=0.5):
    try:
        model = models.resnet50(weights=None)
    except Exception:
        model = models.resnet50(pretrained=False)
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model


def infer_num_classes(state: dict):
    for key in ("fc.bias", "fc.1.bias"):
        if key in state:
            return int(state[key].numel())
    for k, v in state.items():
        if k.endswith("fc.bias") and hasattr(v, "numel"):
            return int(v.numel())
        if k.endswith("fc.1.bias") and hasattr(v, "numel"):
            return int(v.numel())
    raise RuntimeError("Cannot infer number of classes from checkpoint.")


def infer_use_fractal(state: dict):
    keys = state.keys()
    return any(k.startswith("fractal_encoder.") for k in keys) or any(k.startswith("fam.") for k in keys) or ("alpha" in keys)


def infer_n_fractal_ch(state: dict, default: int = 6):
    for key in ("fam.net.0.weight", "fractal_encoder.0.weight"):
        if key in state:
            weight = state[key]
            if hasattr(weight, "shape") and len(weight.shape) >= 2:
                return int(weight.shape[1])
    for k, v in state.items():
        if (k.endswith("fam.net.0.weight") or k.endswith("fractal_encoder.0.weight")) and hasattr(v, "shape") and len(v.shape) >= 2:
            return int(v.shape[1])
    return int(default)


def load_model(model_path, device):
    state = load_torch(model_path, map_location=device)

    if isinstance(state, dict) and ("model_state" in state or "state_dict" in state):
        state = state.get("model_state", state.get("state_dict"))

    if not isinstance(state, dict):
        raise RuntimeError("Expected a state_dict saved with torch.save(model.state_dict(), ...) or a checkpoint dict.")

    state = strip_module_prefix(state)
    num_classes = infer_num_classes(state)
    is_fractal = infer_use_fractal(state)
    n_fractal_ch = infer_n_fractal_ch(state, default=6) if is_fractal else 0

    if is_fractal:
        model = FractalResNet(num_classes=num_classes, dropout=0.5, use_fractal=True, n_fractal_ch=n_fractal_ch).to(device)
    else:
        model = build_standard_resnet50(num_classes, dropout=0.5).to(device)

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print("Warning: missing keys while loading checkpoint:", missing)
    if unexpected:
        print("Warning: unexpected keys while loading checkpoint:", unexpected)

    model.eval()
    return model, is_fractal, num_classes, n_fractal_ch


@torch.no_grad()
def evaluate(model, loader, device, class_names, use_fractal=False):
    y_true, y_pred, paths = [], [], []
    class_correct = Counter()
    class_total = Counter()

    pbar = tqdm(total=len(loader.dataset), desc="Evaluating", unit="img")
    for batch in loader:
        if use_fractal:
            x, m, y, batch_paths = batch
            x = x.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            logits = model(x, m)
        else:
            x, y, batch_paths = batch
            x = x.to(device, non_blocking=True)
            logits = model(x)

        pred = logits.argmax(dim=1).cpu().tolist()
        y = y.tolist()

        for yt, yp, pth in zip(y, pred, batch_paths):
            y_true.append(yt)
            y_pred.append(yp)
            paths.append(pth)
            class_total[class_names[yt]] += 1
            if yt == yp:
                class_correct[class_names[yt]] += 1

        pbar.update(len(y))
    pbar.close()
    return y_true, y_pred, paths, class_correct, class_total


def main():
    parser = argparse.ArgumentParser(description="Evaluate WTMM-trained plant disease model on a test folder.")
    parser.add_argument("--test_dir", default="./CNN_test", help="Root test directory containing class subfolders.")
    parser.add_argument("--model_path", default="./best_model.pth", help="Path to saved model state_dict/checkpoint.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="./test_outputs", help="Where to save CSV reports.")
    parser.add_argument("--save_csv", action="store_true", help="Save per-image predictions to CSV.")
    parser.add_argument(
        "--classes",
        nargs="*",
        default=["bacteria", "fungi", "healthy", "parasites", "viruses"],
        help="Class folder names in the order used by the model.",
    )
    parser.add_argument("--fract_scales", default="16,32,64", help="Comma-separated WTMM scales.")
    parser.add_argument(
        "--color_mode",
        default="RGB",
        choices=["RGB", "NoGreen", "RB"],
        help="Color mode for main image input.",
    )
    parser.add_argument(
        "--fractal_gray_mode",
        default="RGB",
        choices=["RGB", "NoGreen", "RedOnly", "BlueOnly", "LAB_L"],
        help="Grayscale mode for WTMM map computation.",
    )
    parser.add_argument(
        "--wtmm_wavelet",
        default="gaus1",
        choices=["gaus1", "gaus2", "mexh"],
        help="WTMM response operator used during training.",
    )
    parser.add_argument("--wtmm_maxima_percentile", type=float, default=75.0)
    parser.add_argument("--wtmm_ridge_radius", type=int, default=1)
    parser.add_argument("--wtmm_q_min", type=float, default=-2.0)
    parser.add_argument("--wtmm_q_max", type=float, default=2.0)
    parser.add_argument("--wtmm_q_steps", type=int, default=5)
    parser.add_argument("--no_cache_fractal", action="store_true", help="Disable WTMM map caching to disk.")
    args = parser.parse_args()

    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    print("Device:", device)

    class_names = list(args.classes)
    test_root = Path(args.test_dir)

    missing = [c for c in class_names if not (test_root / c).exists()]
    if missing:
        print("Warning: missing class folders:", ", ".join(missing))

    model, use_fractal, num_classes, n_fractal_ch = load_model(args.model_path, device)
    if num_classes != len(class_names):
        raise RuntimeError(
            f"Checkpoint expects {num_classes} classes, but you provided {len(class_names)} class names."
        )

    print(f"Model: {'FractalResNet (WTMM)' if use_fractal else 'Standard ResNet50'}")
    if use_fractal:
        print(f"WTMM channels inferred from checkpoint: {n_fractal_ch}")
    print("Classes:", class_names)

    val_tf = ValTransform(args.img_size)
    scales = tuple(int(x) for x in args.fract_scales.split(",") if x.strip())

    dataset = TestPlantDataset(
        test_root,
        class_names=class_names,
        transform=val_tf,
        use_fractal=use_fractal,
        fractal_scales=scales,
        fractal_gray_mode=args.fractal_gray_mode,
        wtmm_wavelet=args.wtmm_wavelet,
        wtmm_maxima_percentile=args.wtmm_maxima_percentile,
        wtmm_ridge_radius=args.wtmm_ridge_radius,
        wtmm_q_min=args.wtmm_q_min,
        wtmm_q_max=args.wtmm_q_max,
        wtmm_q_steps=args.wtmm_q_steps,
        color_mode=args.color_mode,
        cache_fractal=not args.no_cache_fractal,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    y_true, y_pred, paths, class_correct, class_total = evaluate(
        model, loader, device, class_names, use_fractal=use_fractal
    )

    acc = (np.array(y_true) == np.array(y_pred)).mean() if y_true else 0.0
    correct = sum(int(a == b) for a, b in zip(y_true, y_pred))
    print(f"\nOverall accuracy: {acc:.4f} ({correct}/{len(y_true)})\n")

    print("Per-class accuracy:")
    for cls in class_names:
        total = class_total[cls]
        correct_cls = class_correct[cls]
        ratio = correct_cls / total if total else 0.0
        print(f"  - {cls:<10} {correct_cls:>5}/{total:<5}  ({ratio:.4f})")

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    print("Confusion matrix (rows=true, cols=pred):")
    header = " " * 13 + " ".join(f"{c[:9]:>9}" for c in class_names)
    print(header)
    for i, row in enumerate(cm):
        print(f"{class_names[i][:12]:<12} " + " ".join(f"{int(v):>9}" for v in row))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cm_path = out_dir / "confusion_matrix.csv"
    np.savetxt(cm_path, cm, fmt="%d", delimiter=",")
    print(f"\nSaved confusion matrix to: {cm_path}")

    if args.save_csv:
        pred_path = out_dir / "predictions.csv"
        with pred_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "true_class", "pred_class", "correct"])
            for pth, yt, yp in zip(paths, y_true, y_pred):
                writer.writerow([pth, class_names[yt], class_names[yp], int(yt == yp)])
        print(f"Saved per-image predictions to: {pred_path}")


if __name__ == "__main__":
    main()
