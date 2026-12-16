"""CPU smoke tests with actual bundled weights, synthetic images, no downloads."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from PIL import Image
import numpy as np
from src.config import validate_splits, group_id, WEIGHTS, image_files, resolve_device, guard_preprocessing
from src.inference import load_model, neural_upscale, bicubic_upscale
from src.metrics import psnr_per_image, ssim_per_image
from src.training import Trainer, atomic_save

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(67)

    def test_pretrained_full_image_shapes(self):
        lr = torch.rand(1,3,112,128)
        self.assertEqual(tuple(bicubic_upscale(lr).shape),(1,3,448,512))
        for kind in WEIGHTS:
            model = load_model(kind+'_pretrained',torch.device('cpu'))
            sr = neural_upscale(model,lr,torch.device('cpu'))
            self.assertEqual(tuple(sr.shape),(1,3,448,512))
            self.assertTrue(torch.isfinite(sr).all())
            self.assertTrue(0 <= sr.min() and sr.max() <= 1)
            del model, sr

    def test_final_geometry_tiling(self):
        class Nearest(nn.Module):
            def forward(self,x):
                return torch.nn.functional.interpolate(x,scale_factor=4,mode='nearest')
        lr = torch.rand(1,3,448,512)
        full = neural_upscale(Nearest(),lr,torch.device('cpu'))
        tiled = neural_upscale(Nearest(),lr,torch.device('cpu'),128,32)
        self.assertEqual(tuple(full.shape),(1,3,1792,2048))
        torch.testing.assert_close(full,tiled,rtol=0,atol=0)
        self.assertEqual(tuple(bicubic_upscale(lr).shape),(1,3,1792,2048))

    def test_edsr_step_and_checkpoint(self):
        trainer=Trainer('edsr',torch.device('cpu'))
        trainer.train_mode()
        lr=torch.rand(1,3,8,12); hr=torch.rand(1,3,32,48)
        before=trainer.model.head[0].weight.detach().clone()
        metrics=trainer.step(lr,hr)
        self.assertTrue(np.isfinite(metrics['train_loss']))
        self.assertFalse(torch.equal(before,trainer.model.head[0].weight))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'latest.pth'
            atomic_save(trainer.states(),p)
            restored=Trainer('edsr',torch.device('cpu'))
            restored.restore(torch.load(p,weights_only=True))
            torch.testing.assert_close(restored.model.head[0].weight,trainer.model.head[0].weight)

    def test_esrgan_adversarial_step(self):
        # Substitute only download-dependent feature networks in this smoke test.
        class MockFeatures(nn.Module):
            def __init__(self,*args): super().__init__()
            def forward(self,sr,hr): return (sr-hr).abs().mean()
        with patch('src.training.PerceptualLoss',MockFeatures), patch('src.training.make_lpips',return_value=nn.Identity()):
            trainer=Trainer('esrgan',torch.device('cpu'),gradient_checkpointing=True)
        trainer.train_mode()
        lr=torch.rand(1,3,8,8); hr=torch.rand(1,3,32,32)
        g=trainer.model.conv_first.weight.detach().clone()
        d=next(trainer.discriminator.parameters()).detach().clone()
        metrics=trainer.step(lr,hr)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertFalse(torch.equal(g,trainer.model.conv_first.weight))
        self.assertFalse(torch.equal(d,next(trainer.discriminator.parameters())))
        self.assertTrue(all(p.requires_grad for p in trainer.discriminator.parameters()))

    def test_metrics(self):
        hr=torch.ones(2,3,32,32)*0.5
        sr=hr+0.1
        torch.testing.assert_close(psnr_per_image(sr,hr),torch.tensor([20.,20.]))
        torch.testing.assert_close(ssim_per_image(hr,hr),torch.ones(2))

    def test_split_validation(self):
        self.assertEqual(group_id('R106 00001.jpg'),group_id('r106 00002.jpg'))
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for idx, split in enumerate(('train','val','test')):
                for kind,size in [('hr',(512,448)),('lr',(128,112))]:
                    folder=root/split/kind;folder.mkdir(parents=True)
                    Image.new('RGB',size,(20*idx,60,100)).save(folder/f'r10{idx} 00001.jpg')
            counts,digest=validate_splits(root,3)
            self.assertEqual(counts,{'train':1,'val':1,'test':1})
            self.assertEqual(len(digest),64)
            for kind in ('lr','hr'):
                p=root/'test'/kind/'r102 00001.jpg'
                p.rename(p.with_name('R100 00002.jpg'))
            with self.assertRaises(ValueError): validate_splits(root,3)

    def test_portable_device_selection(self):
        with patch('torch.cuda.is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'CUDA unavailable'):
                resolve_device()
            self.assertEqual(resolve_device('cpu').type, 'cpu')
        with patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.device_count',return_value=1), patch('torch.cuda.current_device',return_value=0):
            self.assertEqual(str(resolve_device()), 'cuda:0')
            with self.assertRaises(ValueError): resolve_device('cuda:1')

    def test_case_insensitive_jpg_and_preprocessing_guard(self):
        with tempfile.TemporaryDirectory(prefix='project with spaces ') as t:
            root=Path(t)
            for name in ('a.JPG','B.jpg','ignore.png'):
                (root/name).touch()
            self.assertEqual([p.name for p in image_files(root)], ['a.JPG','B.jpg'])
            with patch('src.config.MODELS',root):
                guard_preprocessing()
                (root/'edsr').mkdir()
                (root/'edsr'/'latest.pth').touch()
                with self.assertRaises(RuntimeError): guard_preprocessing()

if __name__=='__main__': unittest.main()
