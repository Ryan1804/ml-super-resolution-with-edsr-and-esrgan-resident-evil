"""Full-image x4 fine-tuning; benchmark is a separate, disposable run."""
import time
import tempfile
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint
from src.config import (SPLITS, MODELS, RESULTS, EPOCHS, SEED, SCALE, WEIGHTS,
                        seed_all, validate_splits, file_hash, resolve_device)
from src.dataset import SuperResolutionDataset
from src.inference import load_model, sync
from src.metrics import psnr_per_image, ssim_per_image, make_lpips, lpips_per_image
from src.models.esrgan import Discriminator
from src.losses import PerceptualLoss, discriminator_loss, generator_adversarial_loss


def atomic_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    torch.save(obj, temp)
    temp.replace(path)


def loaders(batch_size, device):
    train, val = [SuperResolutionDataset(SPLITS / s / 'lr', SPLITS / s / 'hr')
                  for s in ('train', 'val')]
    rng = torch.Generator()
    return (DataLoader(train, batch_size=batch_size, shuffle=True, generator=rng,
                       num_workers=0, pin_memory=device.type == 'cuda'),
            DataLoader(val, batch_size=1, shuffle=False, num_workers=0,
                       pin_memory=device.type == 'cuda'), rng)


class Trainer:
    def __init__(self, kind, device, amp=False, partial=False, gradient_checkpointing=True):
        self.kind, self.device = kind, device
        self.amp = bool(amp and device.type == 'cuda')
        self.partial = partial
        self.gradient_checkpointing = gradient_checkpointing
        self.model = load_model(kind + '_pretrained', device)
        if kind == 'esrgan':
            self.model.gradient_checkpointing = gradient_checkpointing
            if partial:
                self.model.conv_first.requires_grad_(False)
                self.model.RRDB_trunk.requires_grad_(False)
            self.discriminator = Discriminator().to(device)
            self.perceptual = PerceptualLoss(gradient_checkpointing).to(device).eval()
            self.optimizer_d = torch.optim.Adam(self.discriminator.parameters(), lr=1e-4)
            self.lpips = make_lpips('cpu')
        self.optimizer = torch.optim.Adam((p for p in self.model.parameters() if p.requires_grad), lr=1e-5)
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.amp)
        self.scaler_d = torch.amp.GradScaler('cuda', enabled=self.amp)

    def autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp)

    def train_mode(self):
        self.model.train()
        if self.kind == 'esrgan':
            self.discriminator.train()

    def step(self, lr, hr):
        lr, hr = lr.to(self.device), hr.to(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        if self.kind == 'edsr':
            with self.autocast():
                sr = self.model(lr)
                loss = F.l1_loss(sr.float(), hr)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite EDSR loss; try AMP=False')
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            return {'train_loss': loss.item()}

        d = self.discriminator
        d.requires_grad_(True)
        self.optimizer_d.zero_grad(set_to_none=True)
        # Discriminator update, no generator activation graph retained.
        with torch.no_grad(), self.autocast():
            detached = self.model(lr)
        with self.autocast():
            real = d(hr)
            fake = d(detached)
            loss_d = discriminator_loss(real.float(), fake.float())
        if not torch.isfinite(loss_d):
            raise FloatingPointError('Non-finite discriminator loss')
        self.scaler_d.scale(loss_d).backward()
        self.scaler_d.step(self.optimizer_d)
        self.scaler_d.update()
        self.optimizer_d.zero_grad(set_to_none=True)
        del real, fake, detached

        d.requires_grad_(False)
        try:
            with self.autocast():
                sr = self.model(lr)
                with torch.no_grad():
                    real = d(hr)
                fake = (checkpoint(d, sr, use_reentrant=False)
                        if self.gradient_checkpointing else d(sr))
                pixel = F.l1_loss(sr.float(), hr)
                perceptual = self.perceptual(sr.float(), hr)
                adversarial = generator_adversarial_loss(real.float(), fake.float())
                loss_g = 0.01 * pixel + perceptual + 0.005 * adversarial
            if not torch.isfinite(loss_g):
                raise FloatingPointError('Non-finite generator loss; try AMP=False')
            self.scaler.scale(loss_g).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        finally:
            d.requires_grad_(True)
        return {'train_loss': loss_g.item(), 'loss_d': loss_d.item(),
                'pixel': pixel.item(), 'perceptual': perceptual.item(), 'adversarial': adversarial.item()}

    @torch.inference_mode()
    def validate(self, loader, limit=None):
        self.model.eval()
        self.optimizer.zero_grad(set_to_none=True)
        if self.kind == 'esrgan':
            self.optimizer_d.zero_grad(set_to_none=True)
        sums, count = {}, 0
        for i, (lr, hr) in enumerate(loader):
            if limit is not None and i >= limit:
                break
            lr, hr = lr.to(self.device), hr.to(self.device)
            # FP32 for validation and both experiments.
            sr = self.model(lr).float()
            if sr.shape != hr.shape or not torch.isfinite(sr).all():
                raise ValueError('Invalid validation output')
            val_loss = F.l1_loss(sr, hr, reduction='none').flatten(1).mean(1)
            sr = sr.clamp(0, 1)
            values = {'val_loss': val_loss, 'psnr': psnr_per_image(sr, hr),
                      'ssim': ssim_per_image(sr, hr)}
            if self.kind == 'esrgan':
                values['lpips'] = lpips_per_image(self.lpips, sr, hr)
            for name, value in values.items():
                sums[name] = sums.get(name, 0.0) + value.sum().item()
            count += lr.size(0)
        if not count:
            raise ValueError("Empty validation dataset")
        return {k: v/count for k, v in sums.items()}

    def states(self):
        result = {'model_state_dict': self.model.state_dict(),
                  'optimizer_state_dict': self.optimizer.state_dict(),
                  'scaler_state_dict': self.scaler.state_dict()}
        if self.kind == 'esrgan':
            result.update(discriminator_state_dict=self.discriminator.state_dict(),
                          optimizer_d_state_dict=self.optimizer_d.state_dict(),
                          scaler_d_state_dict=self.scaler_d.state_dict())
        return result

    def restore(self, checkpoint_data):
        self.model.load_state_dict(checkpoint_data['model_state_dict'], strict=True)
        self.optimizer.load_state_dict(checkpoint_data['optimizer_state_dict'])
        self.scaler.load_state_dict(checkpoint_data['scaler_state_dict'])
        if self.kind == 'esrgan':
            self.discriminator.load_state_dict(checkpoint_data['discriminator_state_dict'], strict=True)
            self.optimizer_d.load_state_dict(checkpoint_data['optimizer_d_state_dict'])
            self.scaler_d.load_state_dict(checkpoint_data['scaler_d_state_dict'])


def run_training(kind, *, epochs=EPOCHS, batch_size=1, amp=False, partial=False,
                 gradient_checkpointing=True, resume=False, benchmark=False, device=None,
                 warmup=3, measured_steps=10):
    if kind not in ('edsr', 'esrgan') or epochs != EPOCHS or batch_size < 1:
        raise ValueError('Expected EDSR/ESRGAN, 20 epochs, positive batch size')
    if partial and kind != 'esrgan':
        raise ValueError('Partial fine-tuning option is ESRGAN only')
    device = resolve_device(device)
    if device.type != 'cuda' and not benchmark:
        raise RuntimeError('CUDA not detected. Check PyTorch CUDA installation before full training.')
    seed_all()
    counts, fingerprint = validate_splits()
    print(f'{kind}: {counts}; device={device}', flush=True)
    train, val, rng = loaders(batch_size, device)
    trainer = Trainer(kind, device, amp, partial, gradient_checkpointing)
    config = {'epochs': epochs, 'batch_size': batch_size, 'amp': trainer.amp,
              'partial': partial, 'gradient_checkpointing': gradient_checkpointing,
              'seed': SEED, 'lr_g': 1e-5, 'lr_d': 1e-4 if kind == 'esrgan' else None,
              'pretrained_sha256': file_hash(WEIGHTS[kind])}
    if benchmark:
        if warmup < 0 or measured_steps < 1 or warmup + measured_steps > len(train):
            raise ValueError('Benchmark requires enough batches for warmup and measurement.')
        trainer.train_mode()
        rng.manual_seed(SEED)
        iterator = iter(train)
        for _ in range(warmup):
            trainer.step(*next(iterator))
        sync(device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(measured_steps):
            trainer.step(*next(iterator))
        sync(device)
        step_seconds = (time.perf_counter()-start)/measured_steps
        start = time.perf_counter()
        trainer.validate(val, limit=min(10, len(val)))
        sync(device)
        val_seconds = (time.perf_counter()-start)*len(val)/min(10,len(val))
        with tempfile.TemporaryDirectory(dir=MODELS if MODELS.is_dir() else None) as directory:
            start = time.perf_counter()
            atomic_save(trainer.states(), Path(directory)/'latest.pth')
            atomic_save({'model_state_dict':trainer.model.state_dict()}, Path(directory)/'best.pth')
            save_seconds = time.perf_counter()-start
        report = {'model': kind, 'seconds_per_step': step_seconds,
                  'estimated_training_hours_20_epochs': (20*(step_seconds*len(train)+val_seconds+save_seconds)+val_seconds)/3600,
                  'estimated_validation_seconds_per_epoch': val_seconds,
                  'checkpoint_save_seconds': save_seconds, 'device':str(device),
                  'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                  'torch_version':str(torch.__version__), 'cuda_build':torch.version.cuda,
                  'peak_allocated_mib': torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
                  'peak_reserved_mib': torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else None,
                  **config}
        print(report, flush=True)
        RESULTS.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([report]).to_csv(RESULTS / f'benchmark_{kind}.csv', index=False)
        return report  # No checkpoint changes, no benchmark iterations counted.

    folder = MODELS / kind
    latest, best = folder / 'latest.pth', folder / 'best.pth'
    criterion = 'psnr' if kind == 'edsr' else 'lpips'
    history = []
    best_score = float('-inf') if kind == 'edsr' else float('inf')
    start_epoch = 1
    if resume:
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        if (saved['kind'] != kind or saved['data_fingerprint'] != fingerprint or saved['config'] != config):
            raise ValueError('Resume configuration or data differs from the checkpoint')
        trainer.restore(saved)
        history, best_score = saved['history'], saved['best_score']
        start_epoch = saved['epoch'] + 1
        # latest is written first; recover best if interrupted between saves.
        if saved.get('is_best'):
            keys = ('kind', 'scale', 'epoch', 'config', 'data_fingerprint', 'metric',
                    'score', 'best_score', 'model_state_dict', 'is_best')
            atomic_save({k:saved[k] for k in keys}, best)
        if not best.exists():
            raise FileNotFoundError(best)
        best_data = torch.load(best, map_location='cpu', weights_only=True)
        if (best_data['epoch'] > saved['epoch'] or best_data['score'] != best_score
                or best_data['data_fingerprint'] != fingerprint or best_data['config'] != config):
            raise RuntimeError('Inconsistent best/latest checkpoint.')
        del saved, best_data
    else:
        if latest.exists() or best.exists():
            raise FileExistsError(f'{folder}: use RESUME=True or archive the old run first')
        baseline = trainer.validate(val)
        history.append({'epoch': 0, **baseline})
        print('Pretrained validation:', baseline, flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, epochs+1):
        seed_all(SEED+epoch)
        rng.manual_seed(SEED+epoch)
        trainer.train_mode()
        start = time.perf_counter()
        sums = {}
        for i, (lr, hr) in enumerate(train, 1):
            metrics = trainer.step(lr, hr)
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + v*lr.size(0)
            if i % 50 == 0 or i == len(train):
                print(f'{kind} epoch {epoch}/{epochs} step {i}/{len(train)}', flush=True)
        validation = trainer.validate(val)
        score = validation[criterion]
        if pd.isna(score):
            raise FloatingPointError(f"Invalid validation {criterion}: {score}")
        improved = score > best_score if kind == 'edsr' else score < best_score
        if improved:
            best_score = score
        record = {'epoch': epoch, **{k:v/len(train.dataset) for k,v in sums.items()},
                  **validation, 'elapsed_seconds': time.perf_counter()-start}
        history.append(record)
        common = {'kind':kind, 'scale':SCALE, 'epoch':epoch, 'config':config,
                  'data_fingerprint':fingerprint, 'metric':criterion, 'score':score,
                  'best_score':best_score, 'is_best':improved}
        states = trainer.states()
        atomic_save({**common, **states, 'history':history}, latest)
        if improved:
            atomic_save({**common, 'model_state_dict':states['model_state_dict']}, best)
        pd.DataFrame(history).to_csv(RESULTS / f'training_metrics_{kind}.csv', index=False)
        print(record, flush=True)
    pd.DataFrame(history).to_csv(RESULTS / f'training_metrics_{kind}.csv', index=False)
    return pd.DataFrame(history)
