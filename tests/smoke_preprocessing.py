"""Optional integration test: 2,004 synthetic JPEGs, a relocated project, no downloads.
Run in a separate process: python tests/smoke_preprocessing.py
"""
import os,sys,shutil,tempfile,json,contextlib
from pathlib import Path
from PIL import Image,ImageDraw
from collections import Counter
src=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='Resident Evil portable ') as t:
 root=Path(t)/'Projeto com espaços'; root.mkdir()
 shutil.copytree(src/'src',root/'src',ignore=shutil.ignore_patterns('__pycache__','*.pt','*.pth'))
 shutil.copytree(src/'notebooks',root/'notebooks')
 os.chdir(root/'notebooks');sys.path.insert(0,str(root));os.environ['MPLBACKEND']='Agg'
 raw=root/'data'/'raw';raw.mkdir(parents=True)
 for i in range(2004):
  # 24 distinct groups, variant names and uppercase extension.
  im=Image.new('RGB',(512,448),(16+(i%16)*12,16+((i//16)%16)*12,16+((i//256)%16)*12))
  draw=ImageDraw.Draw(im); draw.rectangle((50,50,150,150),fill=(235,200,80));draw.rectangle((i%400,250,i%400+30,280),fill=(30,240,220))
  im.save(raw/f'{"R" if i%2 else "r"}{i%24:03d} {i:05d}{".JPG" if i%3==0 else ".jpg"}',quality=95)
 for nb in sorted((root/'notebooks').glob('0[0-3]*.ipynb')):
  env={'__name__':'__main__'}
  for i,cell in enumerate(json.loads(nb.read_text())['cells']):
   if cell['cell_type']!='code':continue
   # All code cells except optional plots (no visual display in integration test).
   if (nb.name.startswith('01') and i==10) or (nb.name.startswith('03') and i==9):continue
   exec(compile(''.join(cell['source']),f'{nb.name}:{i+1}','exec'),env)
  print('NOTEBOOK PASSED',nb.name,flush=True)
 from src.config import validate_splits
 counts, digest=validate_splits();print('FINAL',counts,digest,flush=True)
 assert sum(counts.values())==2004
