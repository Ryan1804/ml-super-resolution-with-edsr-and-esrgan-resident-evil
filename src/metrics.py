import torch
from torchmetrics.functional.image import structural_similarity_index_measure


def psnr_per_image(sr, hr):
    mse = (sr.float() - hr.float()).square().flatten(1).mean(1)
    return -10 * torch.log10(mse)


def ssim_per_image(sr, hr):
    return torch.stack([structural_similarity_index_measure(a[None], b[None], data_range=1.0)
                        for a, b in zip(sr.float(), hr.float())])


def make_lpips(device='cpu'):
    # AlexNet backbone may need one initial download; not in project ZIP.
    import lpips
    return lpips.LPIPS(net='alex').eval().requires_grad_(False).to(device)


def lpips_per_image(metric, sr, hr):
    device = next(metric.parameters()).device
    return metric(sr.float().to(device)*2-1, hr.float().to(device)*2-1).reshape(-1)
