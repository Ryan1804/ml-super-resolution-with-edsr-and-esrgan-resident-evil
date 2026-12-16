import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor, to_pil_image
from src.config import WEIGHTS, MODELS, SCALE
from src.models.edsr import EDSR
from src.models.esrgan import RRDBNet

METHODS = ('bicubic', 'edsr_pretrained', 'edsr_finetuned',
           'esrgan_pretrained', 'esrgan_finetuned')
FINAL_METHODS = ('bicubic', 'edsr_finetuned', 'esrgan_finetuned')


def build_model(kind):
    if kind == 'edsr':
        return EDSR(scale=4, channels=64, num_blocks=16)
    if kind == 'esrgan':
        return RRDBNet(3, 3, 64, 23, 32)
    raise ValueError(kind)


def weight_path(method):
    if method not in METHODS or method == 'bicubic':
        raise ValueError(method)
    kind, version = method.split('_')
    return WEIGHTS[kind] if version == 'pretrained' else MODELS / kind / 'best.pth'


def load_model(method, device, fingerprint=None):
    kind, version = method.split('_')
    path = weight_path(method)
    model = build_model(kind)
    weights = torch.load(path, map_location='cpu', weights_only=True)
    if version == 'finetuned':
        if weights.get('kind') != kind or weights.get('scale') != SCALE:
            raise ValueError(f'Wrong checkpoint: {path}')
        if fingerprint is not None and weights.get('data_fingerprint') != fingerprint:
            raise ValueError(f'Checkpoint belongs to a different split: {path}')
        weights = weights['model_state_dict']
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()


def bicubic_upscale(lr):
    return torch.stack([to_tensor(to_pil_image(x.cpu()).resize(
        (x.shape[-1] * SCALE, x.shape[-2] * SCALE), Image.Resampling.BICUBIC))
        for x in lr])


@torch.inference_mode()
def neural_upscale(model, lr, device, tile_size=None, padding=32):
    if tile_size is None:
        output = model(lr.to(device)).float().cpu()
    else:
        if tile_size < 1 or padding < 0:
            raise ValueError('Invalid tile size or padding')
        n, c, h, w = lr.shape
        output = torch.empty((n, c, h * SCALE, w * SCALE), dtype=torch.float32)
        for y in range(0, h, tile_size):
            for x in range(0, w, tile_size):
                ye, xe = min(y + tile_size, h), min(x + tile_size, w)
                py, px = max(0, y - padding), max(0, x - padding)
                pye, pxe = min(h, ye + padding), min(w, xe + padding)
                sr = model(lr[:, :, py:pye, px:pxe].to(device)).float().cpu()
                cy, cx = (y - py) * SCALE, (x - px) * SCALE
                output[:, :, y*SCALE:ye*SCALE, x*SCALE:xe*SCALE] = sr[
                    :, :, cy:cy+(ye-y)*SCALE, cx:cx+(xe-x)*SCALE]
    if output.shape[-2:] != (lr.shape[-2]*SCALE, lr.shape[-1]*SCALE):
        raise ValueError('Model did not produce x4 output')
    if not torch.isfinite(output).all():
        raise FloatingPointError('Non-finite super-resolution output')
    return output.clamp(0, 1)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
