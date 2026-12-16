from pathlib import Path
import hashlib
import random
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SPLITS = DATA / 'splits'
MODELS = ROOT / 'models'
PRETRAINED = ROOT / 'src' / 'models' / 'pretrained'
RESULTS = ROOT / 'results'
PLOTS = ROOT / 'plots'
SCALE = 4
LR_SIZE = (128, 112)  # PIL width, height
HR_SIZE = (512, 448)
FINAL_SIZE = (2048, 1792)
EXPECTED_COUNT = 2004
EPOCHS = 20
SEED = 67
WEIGHTS = {'edsr': PRETRAINED / 'edsr_baseline_x4-6b446fab.pt',
           'esrgan': PRETRAINED / 'RRDB_ESRGAN_x4.pth'}


def resolve_device(device=None):
    """Default to CUDA; never silently run the production pipeline on CPU."""
    selected = torch.device('cuda' if device is None else device)
    if selected.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Run setup_windows.bat or setup_env.py, select the .venv kernel, then run check_environment.py. Update the NVIDIA driver if necessary.')
        index = torch.cuda.current_device() if selected.index is None else selected.index
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f'GPU index unavailable: {index}')
        return torch.device('cuda', index)
    if selected.type != 'cpu':
        raise ValueError('Supported devices: CUDA or explicit CPU (diagnostics/evaluation).')
    return selected


def image_files(folder):
    """Same extension rule on Windows and Linux; preserve original filenames."""
    return sorted((p for p in Path(folder).iterdir() if p.is_file() and p.suffix.casefold() == '.jpg'),
                  key=lambda p: (p.name.casefold(), p.name)) if Path(folder).is_dir() else []


def guard_preprocessing():
    if any((MODELS / kind / name).exists() for kind in WEIGHTS for name in ('best.pth','latest.pth')):
        raise RuntimeError('Existing training checkpoints. Do not regenerate the dataset; archive the old run first.')


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def group_id(path):
    # Prefix heuristic used by the existing split; case insensitive.
    return Path(path).stem.split()[0].casefold()


def validate_splits(splits=SPLITS, expected=EXPECTED_COUNT):
    """Validate names, groups, dimensions and exact paired file content identity."""
    from PIL import Image
    seen, seen_groups, seen_pixels = set(), set(), set()
    fingerprint = hashlib.sha256()
    counts = {}
    for split in ('train', 'val', 'test'):
        hr_dir, lr_dir = splits / split / 'hr', splits / split / 'lr'
        hr = {p.name: p for p in image_files(hr_dir)}
        lr = {p.name: p for p in image_files(lr_dir)}
        if not hr or hr.keys() != lr.keys():
            raise ValueError(f'Empty or mismatched HR/LR pairs: {split}')
        groups = {group_id(name) for name in hr}
        names = {name.casefold() for name in hr}
        if seen & names or seen_groups & groups or len(names) != len(hr):
            raise ValueError(f'Names/groups overlap or collide in {split}; rerun split notebook.')
        seen.update(names)
        seen_groups.update(groups)
        for name in sorted(hr):
            for path, size in ((hr[name], HR_SIZE), (lr[name], LR_SIZE)):
                with Image.open(path) as image:
                    if image.size != size or image.mode != 'RGB':
                        raise ValueError(f'Invalid image: {path}, {image.size}, {image.mode}')
                    image.load()
                    if path == hr[name]:
                        pixels = hashlib.sha256(image.tobytes()).digest()
                        if pixels in seen_pixels:
                            raise ValueError(f'Duplicate HR pixels: {path}')
                        seen_pixels.add(pixels)
                fingerprint.update(f'{split}/{path.parent.name}/{name}:'.encode())
                fingerprint.update(bytes.fromhex(file_hash(path)))
        counts[split] = len(hr)
    if sum(counts.values()) != expected:
        raise ValueError(f'Expected {expected} pairs, found {counts}')
    return counts, fingerprint.hexdigest()
