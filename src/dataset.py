"""LFW-a dataset utilities: pair parsing, dataset classes, batch samplers."""
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms


# LFW-a audit statistics from the notebook: images are darker than the classic
# 105×105 LFW setting, so use dataset-aware normalization instead of 0.5/0.5.
LFW_A_MEAN = [0.388]
LFW_A_STD = [0.279]


# ── Pair file parser ──────────────────────────────────────────────────────────

def parse_pairs_file(filepath: str, data_root: str) -> Tuple[List, List]:
    """Parse an LFW pairs file.

    Returns:
        same_pairs: list of (img1_path, img2_path, label=1)
        diff_pairs: list of (img1_path, img2_path, label=0)
    """
    with open(filepath) as f:
        lines = f.read().splitlines()

    n = int(lines[0].strip())  # number of pairs per type

    def img_path(name: str, num: int) -> str:
        return os.path.join(data_root, name, f"{name}_{num:04d}.jpg")

    same_pairs, diff_pairs = [], []

    for line in lines[1: n + 1]:
        parts = line.split("\t")
        name, n1, n2 = parts[0], int(parts[1]), int(parts[2])
        same_pairs.append((img_path(name, n1), img_path(name, n2), 1))

    for line in lines[n + 1: 2 * n + 1]:
        parts = line.split("\t")
        name1, n1, name2, n2 = parts[0], int(parts[1]), parts[2], int(parts[3])
        diff_pairs.append((img_path(name1, n1), img_path(name2, n2), 0))

    return same_pairs, diff_pairs


def build_identity_map(
    data_root: str,
    same_pairs: List,
    diff_pairs: List,
) -> Dict[str, List[str]]:
    """Build identity → list[image_path] from images seen in the pairs.

    Used for triplet sampling — ensures we only use the same underlying images
    as the BCE / contrastive experiments (fairness constraint).
    """
    identity_map: Dict[str, List[str]] = defaultdict(set)
    for path1, path2, _ in same_pairs + diff_pairs:
        for path in (path1, path2):
            name = os.path.basename(os.path.dirname(path))
            identity_map[name].add(path)
            
    # keep only identities with ≥2 images (needed for anchor+positive)
    return {k: list(v) for k, v in identity_map.items() if len(v) >= 2}


# ── Picklable Transform Wrappers ──────────────────────────────────────────────

class ApplyCLAHE:
    """Picklable wrapper for CLAHE transform."""
    def __init__(self, clip_limit: float = 2.0, tile_size: int = 8):
        self.transform = CLAHETransform(clip_limit, tile_size)
    
    def __call__(self, img):
        return self.transform(img)


class ApplyCLAHEStrong:
    """Picklable wrapper for stronger CLAHE."""
    def __init__(self, clip_limit: float = 3.0, tile_size: int = 8):
        self.transform = CLAHETransform(clip_limit, tile_size)
    
    def __call__(self, img):
        return self.transform(img)


class ApplyGaussNoise:
    """Picklable wrapper for Gaussian noise."""
    def __init__(self, mean: float = 0.0, std: float = 0.01, p: float = 0.1):
        self.transform = GaussNoise(mean, std, p)
    
    def __call__(self, img):
        return self.transform(img)


class ApplyPerImageNorm:
    """Picklable wrapper for per-image normalization."""
    def __init__(self):
        self.transform = PerImageNormalize()
    
    def __call__(self, img_tensor):
        return self.transform(img_tensor)


# ── Transforms ────────────────────────────────────────────────────────────────

class CLAHETransform:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) for face images.
    
    Falls back to ImageOps.equalize if cv2 is not available.
    """
    def __init__(self, clip_limit: float = 2.0, tile_size: int = 8):
        self.clip_limit = clip_limit
        self.tile_size = tile_size
    
    def __call__(self, img):
        if not CV2_AVAILABLE:
            # Fallback to PIL's equalize
            from PIL import ImageOps
            return ImageOps.equalize(img)
        
        img_np = np.array(img)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=(self.tile_size, self.tile_size))
        return Image.fromarray(clahe.apply(img_np))


class GaussNoise:
    """Add Gaussian noise for robustness."""
    def __init__(self, mean: float = 0.0, std: float = 0.01, p: float = 0.1):
        self.mean = mean
        self.std = std
        self.p = p
    
    def __call__(self, img_or_tensor):
        """Apply to PIL Image or tensor."""
        if np.random.rand() < self.p:
            # Handle both PIL Image and tensor
            if isinstance(img_or_tensor, torch.Tensor):
                # Tensor input
                noise = torch.randn_like(img_or_tensor) * self.std
                return torch.clamp(img_or_tensor + noise, 0, 1)
            else:
                # PIL Image input
                img_np = np.array(img_or_tensor, dtype=np.float32)
                noise = np.random.normal(self.mean, self.std, img_np.shape)
                img_np = np.clip(img_np + noise * 255, 0, 255)
                return Image.fromarray(img_np.astype(np.uint8))
        return img_or_tensor


class PerImageNormalize:
    """Normalize each image individually instead of using dataset statistics."""
    def __call__(self, img_tensor):
        mean = img_tensor.mean()
        std = img_tensor.std()
        if std > 0:
            return (img_tensor - mean) / std
        return img_tensor


# ── Advanced Illumination Normalization ────────────────────────────────────────

class GammaCorrection:
    """Apply gamma correction for luminance adjustment.
    
    Gamma < 1: brightens the image (good for dark faces)
    Gamma > 1: darkens the image (good for overexposed faces)
    """
    def __init__(self, gamma: float = 1.0):
        self.gamma = gamma
        self.inv_gamma = 1.0 / gamma if gamma != 0 else 1.0
    
    def __call__(self, img):
        if isinstance(img, torch.Tensor):
            # Tensor input (range 0-1)
            return torch.pow(img, self.inv_gamma)
        else:
            # PIL Image input
            img_np = np.array(img, dtype=np.float32) / 255.0
            corrected = np.power(img_np, self.inv_gamma)
            return Image.fromarray((corrected * 255).astype(np.uint8))


class RandomGammaCorrection:
    """Apply random gamma correction for robustness to illumination variations."""
    def __init__(self, gamma_range: Tuple[float, float] = (0.7, 1.4), p: float = 0.3):
        self.gamma_range = gamma_range
        self.p = p
    
    def __call__(self, img):
        if np.random.rand() < self.p:
            gamma = np.random.uniform(self.gamma_range[0], self.gamma_range[1])
            return GammaCorrection(gamma)(img)
        return img


class HomomorphicFilter:
    """Apply homomorphic filtering to separate illumination from reflectance.
    
    Reduces shadows and illumination artifacts while preserving facial features.
    Uses Gaussian blur in frequency domain.
    """
    def __init__(self, kernel_size: int = 5, sigma: float = 1.0):
        self.kernel_size = kernel_size
        self.sigma = sigma
    
    def __call__(self, img):
        if not CV2_AVAILABLE:
            # Fallback: just return image as-is
            return img
        
        # Convert to numpy array
        if isinstance(img, torch.Tensor):
            img_np = (img.numpy() * 255).astype(np.uint8)
            if img_np.ndim == 3 and img_np.shape[0] == 1:
                img_np = img_np[0]
        else:
            img_np = np.array(img, dtype=np.uint8)
        
        # Convert to float
        img_float = np.float32(img_np) / 255.0
        
        # Log transform (avoid log(0))
        img_log = np.log(img_float + 1e-8)
        
        # Apply Gaussian blur (high-pass filter approximation)
        blurred = cv2.GaussianBlur(img_log, (self.kernel_size, self.kernel_size), self.sigma)
        
        # High-pass filter: log(img) - blur(log(img))
        high_pass = img_log - blurred
        
        # Exp transform to return to original range
        result = np.exp(high_pass)
        result = np.clip(result, 0, 1) * 255
        
        return Image.fromarray(result.astype(np.uint8))


class GaussianSmoothing:
    """Apply Gaussian blur for noise reduction (preprocessing step)."""
    def __init__(self, kernel_size: int = 3, sigma: float = 0.5, p: float = 0.2):
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.p = p
    
    def __call__(self, img):
        if np.random.rand() < self.p:
            if isinstance(img, torch.Tensor):
                return transforms.GaussianBlur(self.kernel_size, (self.sigma, self.sigma))(img)
            else:
                img_np = np.array(img, dtype=np.uint8)
                blurred = cv2.GaussianBlur(img_np, (self.kernel_size, self.kernel_size), self.sigma)
                return Image.fromarray(blurred)
        return img


# ── Picklable Wrappers for Advanced Techniques ──────────────────────────────

class ApplyGammaCorrection:
    """Picklable wrapper for random gamma correction."""
    def __init__(self, gamma_range: Tuple[float, float] = (0.7, 1.4), p: float = 0.3):
        self.transform = RandomGammaCorrection(gamma_range, p)
    
    def __call__(self, img):
        return self.transform(img)


class ApplyHomomorphicFilter:
    """Picklable wrapper for homomorphic filtering."""
    def __init__(self, kernel_size: int = 5, sigma: float = 1.0):
        self.transform = HomomorphicFilter(kernel_size, sigma)
    
    def __call__(self, img):
        return self.transform(img)


class ApplyGaussianSmoothing:
    """Picklable wrapper for Gaussian smoothing."""
    def __init__(self, kernel_size: int = 3, sigma: float = 0.5, p: float = 0.2):
        self.transform = GaussianSmoothing(kernel_size, sigma, p)
    
    def __call__(self, img):
        return self.transform(img)


def assess_image_quality(img_path: str, blur_threshold: float = 100.0, 
                        exposure_threshold: Tuple[float, float] = (0.05, 0.95)) -> Dict:
    """Assess image quality metrics: blur, exposure, face occupancy.
    
    Args:
        img_path: path to grayscale image
        blur_threshold: Laplacian variance threshold (lower = blurrier)
        exposure_threshold: (min, max) acceptable histogram percentiles
    
    Returns:
        dict with metrics: is_sharp, is_well_exposed, laplacian_var, occupancy_ratio
    """
    if not CV2_AVAILABLE:
        # Fallback: minimal quality check
        try:
            img = Image.open(img_path).convert("L")
            occupancy_ratio = np.count_nonzero(np.array(img)) / (img.size[0] * img.size[1])
            return {
                'is_sharp': True,  # assume sharp if cv2 not available
                'is_well_exposed': True,
                'laplacian_var': 0.0,
                'occupancy_ratio': float(occupancy_ratio),
            }
        except:
            return {'is_sharp': False, 'is_well_exposed': False, 'laplacian_var': 0.0, 'occupancy_ratio': 0.0}
    
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {'is_sharp': False, 'is_well_exposed': False, 'laplacian_var': 0.0, 'occupancy_ratio': 0.0}
    
    # Blur detection (Laplacian variance)
    laplacian_var = cv2.Laplacian(img, cv2.CV_64F).var()
    is_sharp = laplacian_var > blur_threshold
    
    # Exposure check (histogram percentiles)
    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    cumsum = np.cumsum(hist.flatten())
    cumsum = cumsum / cumsum[-1]
    
    p05 = np.searchsorted(cumsum, exposure_threshold[0])
    p95 = np.searchsorted(cumsum, exposure_threshold[1])
    is_well_exposed = (p95 - p05) > 50  # good spread
    
    # Face occupancy (percentage of non-zero pixels)
    occupancy_ratio = np.count_nonzero(img) / img.size
    
    return {
        'is_sharp': is_sharp,
        'is_well_exposed': is_well_exposed,
        'laplacian_var': float(laplacian_var),
        'occupancy_ratio': float(occupancy_ratio),
    }


def filter_dataset_by_quality(pairs: List[Tuple[str, str, int]], 
                              min_occupancy: float = 0.3,
                              blur_threshold: float = 100.0) -> Tuple[List, List]:
    """Filter out low-quality images.
    
    Returns:
        (good_pairs, bad_pairs)
    """
    good_pairs, bad_pairs = [], []
    for pair in pairs:
        path1, path2, label = pair
        q1 = assess_image_quality(path1, blur_threshold)
        q2 = assess_image_quality(path2, blur_threshold)
        
        if (q1['is_sharp'] and q2['is_sharp'] and 
            q1['occupancy_ratio'] > min_occupancy and 
            q2['occupancy_ratio'] > min_occupancy):
            good_pairs.append(pair)
        else:
            bad_pairs.append(pair)
    
    return good_pairs, bad_pairs


def get_train_transform(
    img_size: int,
    use_per_image_norm: bool = False,
    use_enhanced_preprocessing: bool = False,
    use_illumination_norm: bool = False,
) -> transforms.Compose:
    """Training transforms. Default is balanced for face verification.
    
    Balanced by default: maintains original proven performance (~0.85 AUC for triplet).
    Enhanced mode adds CLAHE, stronger augmentation, and noise robustness.
    Illumination normalization adds gamma correction and/or homomorphic filtering.
    """
    transform_list = [
        transforms.Resize((img_size, img_size)),
    ]

    # Illumination normalization (applied early, before augmentation)
    if use_illumination_norm:
        transform_list.append(ApplyGammaCorrection(gamma_range=(0.8, 1.3), p=0.4))
        transform_list.append(ApplyHomomorphicFilter(kernel_size=5, sigma=1.0))
    
    transform_list.extend([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=8,
            translate=(0.03, 0.03),
            scale=(0.97, 1.03),
            shear=3,
        ),
        transforms.RandomApply(
            [transforms.ColorJitter(brightness=0.15, contrast=0.15)],
            p=0.7,
        ),
        transforms.RandomAutocontrast(p=0.2),
    ])

    if use_enhanced_preprocessing:
        # Insert CLAHE early for enhanced preprocessing path
        transform_list.insert(1 if not use_illumination_norm else 3, ApplyCLAHE())
        transform_list.append(transforms.RandomAdjustSharpness(sharpness_factor=1.3, p=0.15))

    transform_list.append(transforms.ToTensor())

    if use_enhanced_preprocessing:
        # Only apply aggressive augmentations in enhanced mode
        transform_list.append(transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)))
        transform_list.append(transforms.RandomApply([
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3))
        ], p=0.2))

    if use_per_image_norm:
        transform_list.append(ApplyPerImageNorm())
    else:
        transform_list.append(transforms.Normalize(mean=LFW_A_MEAN, std=LFW_A_STD))

    return transforms.Compose(transform_list)


def get_val_transform(
    img_size: int,
    use_per_image_norm: bool = False,
    use_enhanced_preprocessing: bool = False,
    use_illumination_norm: bool = False,
) -> transforms.Compose:
    """Validation transforms keep preprocessing stable and deterministic."""
    transform_list = [
        transforms.Resize((img_size, img_size)),
    ]

    # Illumination normalization (deterministic)
    if use_illumination_norm:
        transform_list.append(GammaCorrection(gamma=1.1))  # Fixed gamma for validation
        transform_list.append(ApplyHomomorphicFilter(kernel_size=5, sigma=1.0))

    if use_enhanced_preprocessing:
        transform_list.append(ApplyCLAHE())

    transform_list.append(transforms.ToTensor())

    if use_per_image_norm:
        transform_list.append(ApplyPerImageNorm())
    else:
        transform_list.append(transforms.Normalize(mean=LFW_A_MEAN, std=LFW_A_STD))

    return transforms.Compose(transform_list)


# ── Pair dataset (for BCE and contrastive) ────────────────────────────────────

class LFWPairDataset(Dataset):
    """Dataset that yields (img1, img2, label) pairs.

    label=1 → same person, label=0 → different person.
    """

    def __init__(
        self,
        pairs: List[Tuple[str, str, int]],
        transform: Optional[transforms.Compose] = None,
    ):
        self.pairs = pairs
        self.transform = transform
        self._img_cache: Dict[str, np.ndarray] = {}

    def _load_image(self, path: str) -> Image.Image:
        if path not in self._img_cache:
            self._img_cache[path] = np.array(Image.open(path).convert("L"))
        return Image.fromarray(self._img_cache[path], mode="L")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        path1, path2, label = self.pairs[idx]
        img1 = self._load_image(path1)
        img2 = self._load_image(path2)
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        return img1, img2, torch.tensor(label, dtype=torch.float32)


# ── PK batch sampler (for online triplet mining) ──────────────────────────────

class PKSampler(Sampler):
    """Samples P identities × K images per batch for online triplet mining.

    Args:
        identity_map: dict mapping identity → list of image indices in dataset
        P: number of identities per batch
        K: number of images per identity
        n_batches: how many batches per epoch
    """

    def __init__(
        self,
        identity_to_indices: Dict[str, List[int]],
        P: int,
        K: int,
        n_batches: int,
    ):
        self.identity_to_indices = identity_to_indices
        self.identities = [k for k, v in identity_to_indices.items() if len(v) >= K]
        self.P = P
        self.K = K
        self.n_batches = n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            selected = random.sample(self.identities, min(self.P, len(self.identities)))
            batch = []
            for identity in selected:
                indices = self.identity_to_indices[identity]
                if len(indices) >= self.K:
                    batch.extend(random.sample(indices, self.K))
                else:
                    batch.extend(random.choices(indices, k=self.K))
            yield batch

    def __len__(self) -> int:
        return self.n_batches


class LFWTripletDataset(Dataset):
    """Dataset that yields individual images with their identity label.

    Used with PKSampler; online mining is performed in the training loop.
    """

    def __init__(
        self,
        identity_map: Dict[str, List[str]],
        transform: Optional[transforms.Compose] = None,
    ):
        self.transform = transform
        self._img_cache: Dict[str, np.ndarray] = {}
        # build flat list of (image_path, identity_id)
        self.samples: List[Tuple[str, int]] = []
        self.identity_to_indices: Dict[str, List[int]] = defaultdict(list)

        for identity_id, (name, paths) in enumerate(sorted(identity_map.items())):
            for path in paths:
                idx = len(self.samples)
                self.samples.append((path, identity_id))
                self.identity_to_indices[name].append(idx)

        self.identity_names = sorted(identity_map.keys())

    def _load_image(self, path: str) -> Image.Image:
        if path not in self._img_cache:
            self._img_cache[path] = np.array(Image.open(path).convert("L"))
        return Image.fromarray(self._img_cache[path], mode="L")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, identity_id = self.samples[idx]
        img = self._load_image(path)
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(identity_id, dtype=torch.long)


# ── Dataset factory ───────────────────────────────────────────────────────────

def make_pair_loaders(
    train_pairs: List,
    val_pairs: List,
    test_pairs: List,
    img_size: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool = False,
    use_quality_filter: bool = False,
    use_per_image_norm: bool = False,
    use_enhanced_preprocessing: bool = False,
    use_illumination_norm: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create pair loaders with optional quality filtering and preprocessing.
    
    Args:
        use_quality_filter: if True, filter out blurry/poorly exposed images
        use_per_image_norm: if True, normalize each image individually instead of dataset-wide
        use_enhanced_preprocessing: if True, add CLAHE and stronger augmentation
        use_illumination_norm: if True, apply gamma correction and homomorphic filtering
    """
    # Optional quality filtering
    if use_quality_filter:
        train_pairs, _ = filter_dataset_by_quality(train_pairs)
        val_pairs, _ = filter_dataset_by_quality(val_pairs)
        test_pairs, _ = filter_dataset_by_quality(test_pairs)
        print(f"After quality filtering: train={len(train_pairs)}, val={len(val_pairs)}, test={len(test_pairs)}")
    
    train_ds = LFWPairDataset(
        train_pairs,
        transform=get_train_transform(img_size, use_per_image_norm, use_enhanced_preprocessing, use_illumination_norm),
    )
    val_ds = LFWPairDataset(
        val_pairs,
        transform=get_val_transform(img_size, use_per_image_norm, use_enhanced_preprocessing, use_illumination_norm),
    )
    test_ds = LFWPairDataset(
        test_pairs,
        transform=get_val_transform(img_size, use_per_image_norm, use_enhanced_preprocessing, use_illumination_norm),
    )

    pw = num_workers > 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=pw,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=pw,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=pw,
    )
    return train_loader, val_loader, test_loader


def make_triplet_loader(
    identity_map: Dict[str, List[str]],
    img_size: int,
    P: int,
    K: int,
    n_batches: int,
    num_workers: int,
    train: bool = True,
    pin_memory: bool = False,
    use_per_image_norm: bool = False,
    use_enhanced_preprocessing: bool = False,
    use_illumination_norm: bool = False,
) -> DataLoader:
    """Create triplet loader with PK sampling.

    Args:
        use_per_image_norm: if True, normalize each image individually
        use_enhanced_preprocessing: enable the stronger augmentation stack
        use_illumination_norm: if True, apply gamma correction and homomorphic filtering
    """
    transform = (
        get_train_transform(img_size, use_per_image_norm, use_enhanced_preprocessing, use_illumination_norm)
        if train
        else get_val_transform(img_size, use_per_image_norm, use_enhanced_preprocessing, use_illumination_norm)
    )
    dataset = LFWTripletDataset(identity_map, transform=transform)
    sampler = PKSampler(dataset.identity_to_indices, P=P, K=K, n_batches=n_batches)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )


# ── Visualization & Validation ──────────────────────────────────────────────────

def visualize_batch(batch: Tuple, title: str = "Batch Visualization", figsize: Tuple[int, int] = (15, 8)) -> None:
    """Visualize a batch of augmented pairs for quality inspection.
    
    Args:
        batch: (img1, img2, labels) from DataLoader
        title: title for the plot
        figsize: figure size
    """
    imgs1, imgs2, labels = batch
    batch_size = min(8, len(imgs1))
    
    fig, axes = plt.subplots(2, batch_size, figsize=figsize)
    
    for i in range(batch_size):
        # Denormalize for visualization
        img1 = imgs1[i].cpu().numpy()
        img2 = imgs2[i].cpu().numpy()
        
        # Handle both single-channel and RGB
        if img1.shape[0] == 1:
            img1 = img1[0]
            img2 = img2[0]
        else:
            img1 = img1.transpose(1, 2, 0)
            img2 = img2.transpose(1, 2, 0)
        
        axes[0, i].imshow(img1, cmap='gray')
        axes[0, i].set_title(f"Label: {int(labels[i].item())}")
        axes[0, i].axis('off')
        
        axes[1, i].imshow(img2, cmap='gray')
        axes[1, i].axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def analyze_dataset_quality(pairs: List[Tuple[str, str, int]], sample_size: int = 100) -> Dict:
    """Analyze quality distribution of dataset.
    
    Args:
        pairs: list of (path1, path2, label) tuples
        sample_size: number of images to sample
    
    Returns:
        dict with quality statistics
    """
    sample_pairs = random.sample(pairs, min(sample_size, len(pairs)))
    
    sharp_count = 0
    exposed_count = 0
    occupancy_ratios = []
    laplacian_vars = []
    
    for path1, path2, _ in sample_pairs:
        for path in [path1, path2]:
            quality = assess_image_quality(path)
            if quality['is_sharp']:
                sharp_count += 1
            if quality['is_well_exposed']:
                exposed_count += 1
            occupancy_ratios.append(quality['occupancy_ratio'])
            laplacian_vars.append(quality['laplacian_var'])
    
    total_samples = len(sample_pairs) * 2
    
    return {
        'total_samples': total_samples,
        'sharp_percentage': 100 * sharp_count / total_samples,
        'well_exposed_percentage': 100 * exposed_count / total_samples,
        'mean_occupancy': float(np.mean(occupancy_ratios)),
        'mean_laplacian_var': float(np.mean(laplacian_vars)),
        'std_laplacian_var': float(np.std(laplacian_vars)),
    }

