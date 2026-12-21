import sys,tempfile,json,subprocess,os
from pathlib import Path
import numpy as np
code=Path(__file__).resolve().parents[1];sys.path.insert(0,str(code))
from model import SHAPE,CHANNELS
from split_data import prepare
with tempfile.TemporaryDirectory(prefix='d2-holdout-ddp-') as tmp:
 p=Path(tmp);cache=p/'cache';cache.mkdir();rng=np.random.default_rng(1)
 m={'channel_names':list(CHANNELS),'shape_per_sample':list(SHAPE),'smoke_hours_per_year':2,'coordinates':{'lat':np.linspace(28,17,45).tolist(),'lon':np.linspace(106,120,57).tolist()}}
 (cache/'manifest.json').write_text(json.dumps(m))
 for i,s in enumerate(('train','val','test')):
  x=rng.normal(size=(2,*SHAPE)).astype('float32');x[:,43]+=101000
  np.save(cache/f'{s}.npy',x);np.save(cache/f'{s}_time.npy',np.datetime64('2018-01-01T00','h')+np.arange(i*2,i*2+2).astype('timedelta64[h]'))
 prepare(cache,p/'split',True)
 subprocess.run([sys.executable,'-m','torch.distributed.run','--nproc-per-node=2','--master-port=29791',str(code/'train.py'),'--cache',str(cache),'--split-dir',str(p/'split'),'--output',str(p/'run'),'--allow-smoke','--device','cpu','--epochs','1','--batch-size','2'],check=True,env={**os.environ,'OMP_NUM_THREADS':'1'})
 assert json.loads((p/'run'/'config.json').read_text())['world_size']==2
 print('PASS: two-process DDP train/validation/checkpoint with new split')
