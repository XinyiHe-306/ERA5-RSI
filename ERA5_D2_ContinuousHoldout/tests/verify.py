import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import torch
CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from model import CHANNELS, SHAPE
from split_data import prepare, load_split, make_indices, PooledFields

def run(args, ok=True):
    result=subprocess.run([sys.executable,str(CODE/'train.py'),*args],capture_output=True,text=True,env={**os.environ,'OMP_NUM_THREADS':'1'})
    if (result.returncode == 0) != ok: raise AssertionError(result.stdout+'\n'+result.stderr)
    if ok: print(result.stdout,flush=True)
    return result

with tempfile.TemporaryDirectory(prefix='era5-d2-contiguous-') as tmp:
    root=Path(tmp);cache=root/'cache';cache.mkdir()
    manifest={'channel_names':list(CHANNELS),'shape_per_sample':list(SHAPE),'smoke_hours_per_year':8,
              'coordinates':{'lat':np.linspace(28,17,45).tolist(),'lon':np.linspace(106,120,57).tolist()}}
    (cache/'manifest.json').write_text(json.dumps(manifest))
    rng=np.random.default_rng(9)
    x=rng.normal(size=(10,*SHAPE)).astype('float32');x[:,43]+=101000
    # Last 8 channels are upper winds, surface etc.; pressure validity is intentional.
    times=np.datetime64('2018-01-01T00','h')+np.arange(10).astype('timedelta64[h]')
    for split,rows in [('train',slice(0,4)),('val',slice(4,7)),('test',slice(7,10))]:
        np.save(cache/f'{split}.npy',x[rows]);np.save(cache/f'{split}_time.npy',times[rows])
    split=root/'split';prepare(cache,split,True)
    manifest,arrays,alltimes,tr,va,mean,std,identity=load_split(cache,split,True)
    assert len(tr)==8 and len(va)==2 and len(np.intersect1d(tr,va))==0
    assert np.all(np.diff(va)==1) and np.array_equal(np.sort(np.r_[tr,va]),np.arange(10))
    expected=x[tr].transpose(1,0,2,3).reshape(44,-1).astype('float64')
    np.testing.assert_allclose(mean,expected.mean(1).astype('float32'),rtol=0,atol=0)
    np.testing.assert_allclose(std,expected.std(1).astype('float32'),rtol=1e-6)
    ds=PooledFields(arrays,alltimes,tr,list(range(44)),mean,std)
    for i,row in enumerate(tr):
        values,valid=ds[i]
        np.testing.assert_allclose(values[43],(x[row,43]-mean[43])/std[43])
    # Perturb ONLY held-out fields and refit. Train normalization must be identical.
    changed=x.copy();changed[va]+=500
    for name,rows in [('train',slice(0,4)),('val',slice(4,7)),('test',slice(7,10))]:
        np.save(cache/f'{name}.npy',changed[rows])
    prepare(cache,root/'perturbed',True)
    with np.load(root/'perturbed'/'normalization.npz') as new:
        assert np.array_equal(new['mean'],mean) and np.array_equal(new['std'],std)
    try: load_split(cache,split,True)
    except ValueError: pass
    else: raise AssertionError('Modified source not rejected')
    # Use the perturbed cache consistently from here; its normalization excludes val.
    split=root/'perturbed'
    common=['--cache',str(cache),'--split-dir',str(split),'--allow-smoke','--device','cpu','--batch-size','8']
    a=root/'resumed';b=root/'full'
    run([*common,'--output',str(a),'--epochs','1'])
    run([*common,'--output',str(a),'--epochs','2','--resume',str(a/'last.pt')])
    run([*common,'--output',str(b),'--epochs','2'])
    left=torch.load(a/'last.pt',weights_only=True);right=torch.load(b/'last.pt',weights_only=True)
    assert left['history']==right['history']
    for key in left['model']:torch.testing.assert_close(left['model'][key],right['model'][key],rtol=0,atol=0)
    metrics=json.loads((a/'metrics.json').read_text());assert 'test' not in metrics and metrics['independent_test'] is False
    old=dict(left);old['checkpoint_type']='stacked_d_converge_full_state_v2';torch.save(old,root/'old.pt')
    rejected=run([*common,'--output',str(root/'invalid'),'--epochs','3','--resume',str(root/'old.pt')],False)
    assert 'legacy weights forbidden' in rejected.stderr
    print('PASS: contiguous/exhaustive split; train-only normalization; validation perturbation isolation; virtual dataset; source change guard; real D2 CPU train; exact resume; legacy rejection; no test evaluation',flush=True)
