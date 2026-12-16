"""Controlled x4 reconstruction and exploratory x4 enlargement of original HR."""
import csv
import json
import time
import gc
import tempfile
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor, to_pil_image
from torch.utils.data import DataLoader
from src.config import (DATA, SPLITS, RESULTS, PLOTS, LR_SIZE, HR_SIZE, FINAL_SIZE,
                        EXPECTED_COUNT, EPOCHS, MODELS, validate_splits, file_hash, resolve_device, image_files)
from src.dataset import SuperResolutionDataset
from src.inference import (METHODS, FINAL_METHODS, load_model, weight_path, bicubic_upscale,
                           neural_upscale, sync)
from src.metrics import psnr_per_image, ssim_per_image, make_lpips, lpips_per_image


def release(device):
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def upscale(method, model, lr, device, tile=None, padding=32):
    return (bicubic_upscale(lr) if method == 'bicubic' else
            neural_upscale(model, lr, device, tile, padding))


def require_completed_training(fingerprint):
    for kind in ('edsr', 'esrgan'):
        latest = torch.load(MODELS/kind/'latest.pth',map_location='cpu',weights_only=True)
        best = torch.load(MODELS/kind/'best.pth',map_location='cpu',weights_only=True)
        if (latest.get('epoch') != EPOCHS or latest.get('data_fingerprint') != fingerprint
                or latest.get('kind') != kind or best.get('kind') != kind
                or best.get('data_fingerprint') != fingerprint
                or not 1 <= best.get('epoch',0) <= EPOCHS
                or best.get('score') != latest.get('best_score')
                or best.get('config') != latest.get('config')):
            raise ValueError(f'{kind}: complete all 20 epochs with the same dataset before evaluation.')
        del latest, best


def evaluate(device=None):
    device = resolve_device(device)
    counts, fingerprint = validate_splits()
    require_completed_training(fingerprint)
    dataset = SuperResolutionDataset(SPLITS / 'test/lr', SPLITS / 'test/hr')
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    metric = make_lpips('cpu')
    folder = RESULTS / 'experiment_1'
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for method in METHODS:
        model = None if method == 'bicubic' else load_model(method, device, fingerprint)
        sample = dataset[0][0].unsqueeze(0)
        for _ in range(2):
            upscale(method, model, sample, device)
        sync(device)
        print('Evaluating', method, flush=True)
        with torch.inference_mode():
            for index, (lr, hr) in enumerate(loader):
                sync(device)
                start = time.perf_counter()
                sr = upscale(method, model, lr, device)
                sync(device)
                elapsed = time.perf_counter()-start
                if sr.shape != hr.shape or tuple(hr.shape[-2:]) != HR_SIZE[::-1]:
                    raise ValueError('Invalid Experiment 1 dimensions')
                results.append({'filename':dataset.lr_images[index].name, 'method':method,
                                'psnr':psnr_per_image(sr,hr).item(), 'ssim':ssim_per_image(sr,hr).item(),
                                'lpips':lpips_per_image(metric,sr,hr).item(),
                                'inference_seconds':elapsed})
                if (index+1) % 50 == 0:
                    print(f'{index+1}/{len(dataset)}', flush=True)
        del model
        release(device)
        pd.DataFrame(results).to_csv(folder/'evaluation_per_image.csv',index=False)
    df = pd.DataFrame(results)
    assert len(df) == counts['test'] * len(METHODS)
    summary = df.groupby('method',sort=False).agg(
        psnr_mean=('psnr','mean'), psnr_std=('psnr','std'),
        ssim_mean=('ssim','mean'), ssim_std=('ssim','std'),
        lpips_mean=('lpips','mean'), lpips_std=('lpips','std'),
        inference_mean_seconds=('inference_seconds','mean'), evaluated_images=('filename','count'))
    summary.to_csv(folder/'evaluation_summary.csv')
    (folder/'protocol.json').write_text(json.dumps({'data_fingerprint':fingerprint,
        'methods':{m: None if m=='bicubic' else file_hash(weight_path(m)) for m in METHODS},
        'input_size':LR_SIZE, 'output_size':HR_SIZE, 'rgb_range':[0,1], 'border_crop':0,
        'lpips':'alex RGB [-1,1]', 'neural_device':str(device), 'bicubic_device':'cpu',
        'inference_precision':'fp32', 'timing':'upscale including transfers, excluding metrics and file IO'},indent=2),encoding='utf-8')
    return summary


def source_images(test_only=False):
    cleaned = {p.name:p for p in image_files(DATA/'cleaned')}
    test = {p.name:p for p in image_files(SPLITS/'test/hr')}
    if len(cleaned) != EXPECTED_COUNT or not test.keys() <= cleaned.keys():
        raise ValueError('Missing cleaned images or mismatched test set')
    # Confirm that Experiment 2 uses the identical original files, not Experiment 1 outputs.
    for split in ('train','val','test'):
        for p in image_files(SPLITS/split/'hr'):
            if p.name not in cleaned or file_hash(p) != file_hash(cleaned[p.name]):
                raise ValueError(f'Original HR differs from split: {p.name}')
    order = sorted(test) + ([] if test_only else sorted(cleaned.keys()-test.keys()))
    return [cleaned[name] for name in order]


def valid_png(path):
    if not path.exists():
        return False
    try:
        with Image.open(path) as image:
            if image.size != FINAL_SIZE or image.format != 'PNG' or image.mode != 'RGB':
                return False
            image.verify()
        return True
    except (OSError, ValueError, SyntaxError):
        return False


def choose_tile(method, model, sample, device, padding):
    # Choose once per model to keep the inference policy consistent for all images.
    if method == 'bicubic':
        return None
    for tile in (None, 128, 96, 64):
        try:
            upscale(method, model, sample, device, tile, padding)
            sync(device)
            return tile
        except torch.cuda.OutOfMemoryError:
            if device.type != 'cuda':
                raise
        release(device)
    raise RuntimeError('No inference tile fits VRAM; change settings explicitly.')


def benchmark_final(device=None, padding=32, samples=3):
    """Measure inference including PNG output, using test originals only, no persistent images."""
    device = resolve_device(device)
    _, fingerprint = validate_splits()
    require_completed_training(fingerprint)
    paths = source_images(test_only=True)[:samples]
    if not paths:
        raise ValueError('Need at least one test image')
    records = []
    with tempfile.TemporaryDirectory() as directory:
        for method in FINAL_METHODS:
            model = None if method == 'bicubic' else load_model(method,device,fingerprint)
            with Image.open(paths[0]) as im:
                sample = to_tensor(im.convert('RGB')).unsqueeze(0)
            tile = choose_tile(method,model,sample,device,padding)
            if method == 'bicubic':
                bicubic_upscale(sample)
            sync(device)
            timings = []
            for i,path in enumerate(paths):
                start = time.perf_counter()
                with Image.open(path) as im:
                    lr = to_tensor(im.convert('RGB')).unsqueeze(0)
                sr = upscale(method,model,lr,device,tile,padding)
                output = to_pil_image(sr[0].mul(255).round().to(torch.uint8))
                output.save(Path(directory)/f'{method}_{i}.png',format='PNG',compress_level=1)
                sync(device)
                timings.append(time.perf_counter()-start)
            mean = sum(timings)/len(timings)
            records.append({'method':method,'samples':len(paths),'seconds_per_image':mean,
                            'hours_for_2004':mean*EXPECTED_COUNT/3600,'tile_size':tile,'padding':padding})
            del model
            release(device)
    report = pd.DataFrame(records)
    RESULTS.mkdir(parents=True,exist_ok=True)
    report.to_csv(RESULTS/'benchmark_experiment_2.csv',index=False)
    print('Estimated combined hours:',report['hours_for_2004'].sum(),flush=True)
    return report


def generate_final(device=None, test_only=False, padding=32):
    device = resolve_device(device)
    _, fingerprint = validate_splits()
    require_completed_training(fingerprint)
    paths = source_images(test_only)
    folder = RESULTS/'experiment_2'
    folder.mkdir(parents=True,exist_ok=True)
    test_names = {p.name for p in image_files(SPLITS/'test/hr')}
    # All methods use the same set/order; prioritise all test outputs before other images.
    batches = [[p for p in paths if p.name in test_names]]
    if not test_only:
        batches.append([p for p in paths if p.name not in test_names])
    log = folder/'inference_log.csv'
    fields = ['filename','method','seconds','tile_size','padding','status','error']
    for batch in batches:
        if not batch:
            continue
        for method in FINAL_METHODS:
            outdir = folder/method
            outdir.mkdir(exist_ok=True)
            model = None if method=='bicubic' else load_model(method,device,fingerprint)
            manifest = outdir/'protocol.json'
            spec = {'data_fingerprint':fingerprint,'method':method,
                    'weight_sha256':None if method=='bicubic' else file_hash(weight_path(method)),
                    'input_size':list(HR_SIZE),'output_size':list(FINAL_SIZE),
                    'device':'cpu' if method=='bicubic' else str(device), 'padding':padding,
                    'torch_version':str(torch.__version__),
                    'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' and method!='bicubic' else None}
            if manifest.exists():
                previous = json.loads(manifest.read_text(encoding='utf-8'))
                tile = previous.pop('tile_size')
                if previous != spec:
                    raise ValueError(f'Existing outputs have a different protocol: {outdir}. Archive them first.')
            else:
                if any(outdir.glob('*.png')):
                    raise ValueError(f'Existing outputs without protocol: {outdir}')
                with Image.open(batch[0]) as image:
                    sample = to_tensor(image.convert('RGB')).unsqueeze(0)
                tile = choose_tile(method,model,sample,device,padding)
                manifest.write_text(json.dumps({**spec,'tile_size':tile},indent=2),encoding='utf-8')
            print(f'{method}: {len(batch)} images; tile={tile}', flush=True)
            with log.open('a', newline='',encoding='utf-8') as f:
                writer = csv.DictWriter(f,fieldnames=fields)
                if f.tell()==0:
                    writer.writeheader()
                for index,path in enumerate(batch,1):
                    output = outdir/f'{path.stem}.png'
                    if valid_png(output):
                        continue
                    start = time.perf_counter()
                    row = {'filename':path.name,'method':method,'tile_size':tile,'padding':padding}
                    try:
                        with Image.open(path) as image:
                            if image.size != HR_SIZE:
                                raise ValueError(f'Invalid original: {path}')
                            lr = to_tensor(image.convert('RGB')).unsqueeze(0)
                        sr = upscale(method,model,lr,device,tile,padding)
                        if tuple(sr.shape[-2:]) != FINAL_SIZE[::-1]:
                            raise ValueError('Invalid Experiment 2 dimensions')
                        image = to_pil_image(sr[0].mul(255).round().to(torch.uint8))
                        temp = output.with_suffix('.tmp.png')
                        image.save(temp,format='PNG',compress_level=1)
                        temp.replace(output)
                        row['status'] = 'success'
                    except Exception as e:
                        row.update(status='error',error=str(e))
                        raise
                    finally:
                        row['seconds'] = time.perf_counter()-start
                        writer.writerow(row)
                        f.flush()
                    if index%25==0 or index==len(batch):
                        print(f'{method}: {index}/{len(batch)}',flush=True)
            del model
            release(device)
    for method in FINAL_METHODS:
        if not all(valid_png(folder/method/f'{p.stem}.png') for p in paths):
            raise RuntimeError(f'Incomplete outputs: {method}')
    return folder


def plot_final(n=10, crop_box=(100,100,300,300)):
    import matplotlib.pyplot as plt
    paths = sorted(image_files(SPLITS/'test/hr'))[:n]
    folder = RESULTS/'experiment_2'
    plot_dir = PLOTS/'experiment_2'
    plot_dir.mkdir(parents=True,exist_ok=True)
    scaled = tuple(x*4 for x in crop_box)
    for path in paths:
        with Image.open(DATA/'cleaned'/path.name) as im:
            original = im.convert('RGB')
        images = [original]
        for method in FINAL_METHODS:
            with Image.open(folder/method/f'{path.stem}.png') as im:
                images.append(im.convert('RGB'))
        for label, boxes in [('full',None),('crop',[crop_box]+[scaled]*3)]:
            fig,axes=plt.subplots(1,4,figsize=(16,5))
            for i,(ax,img,title) in enumerate(zip(axes,images,['Original']+list(FINAL_METHODS))):
                ax.imshow(img if boxes is None else img.crop(boxes[i]))
                ax.set_title(title)
                ax.axis('off')
            fig.tight_layout()
            fig.savefig(plot_dir/f'{path.stem}_{label}.png',dpi=180,bbox_inches='tight')
            plt.close(fig)
