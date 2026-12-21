"""Reevaluate both best checkpoints on identical unsampled validation masks."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from model import AxialAutoencoder, CHANNELS
from split_data import load_split, PooledFields, digest
from tail_sampling import load_tail
from train import evaluate, write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=Path('/mnt/era5-project/ERA5_axial_cache_v1'))
    p.add_argument('--split-dir',type=Path,default=Path('/mnt/era5-project/ERA5_axial_runs/ERA5_D2_ContinuousHoldout_20261209_s42_split'))
    p.add_argument('--tail-dir',type=Path)
    p.add_argument('--baseline-run',type=Path,default=Path('/mnt/era5-project/ERA5_axial_runs/ERA5_D2_ContinuousHoldout_20261209_s42'))
    p.add_argument('--candidate-run',type=Path,default=Path('/mnt/era5-project/ERA5_axial_runs/ERA5_D2_AsymWind_20261214_s42'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--allow-smoke',action='store_true')
    a=p.parse_args()
    if a.output.exists():raise ValueError('Choose a NEW comparison output directory')
    if a.batch_size<1:raise ValueError('Invalid batch size')
    if a.tail_dir is None:a.tail_dir=Path(str(a.split_dir)+'_wind_tail_v1')
    m,arrays,times,_,rows,mean,std,identity=load_split(a.cache,a.split_dir,a.allow_smoke)
    tail,tid,_=load_tail(a.cache,a.split_dir,a.tail_dir,a.allow_smoke)
    channels=[m['channel_names'].index(c) for c in CHANNELS]
    ds=PooledFields(arrays,times,rows,channels,mean,std)
    loader=DataLoader(ds,batch_size=a.batch_size)
    lat=np.asarray(m['coordinates']['lat'],dtype=np.float32)
    device=torch.device(a.device)
    if device.type=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    area=torch.from_numpy(np.cos(np.deg2rad(lat))).to(device)[None,None,:,None]
    context={'mean':mean,'std':std,'grid_p95':tail['grid_p95'],'lat':lat}
    states={};architecture=None;reference_config=None
    for name,folder in [('baseline',a.baseline_run),('asym_wind',a.candidate_run)]:
        config=json.loads((folder/'config.json').read_text())
        state=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        if (config.get('seed')!=42 or config.get('initialization')!='random'
                or config.get('split_identity')!=identity or state.get('split_identity')!=identity
                or state['channels']!=list(CHANNELS)
                or not torch.equal(state['mean'],torch.from_numpy(mean))
                or not torch.equal(state['std'],torch.from_numpy(std))):
            raise ValueError(f'{name} has incompatible training split/initialization/normalization')
        if name == 'asym_wind' and (config.get('sampling') != 'uniform'
                or config.get('tail_identity') != tid or config.get('wind_weight', 0) <= 0
                or config['wind_weight'] != state.get('wind_weight')
                or config['gate_width'] != state.get('gate_width')):
            raise ValueError('Candidate must be the uniform-sampling asymmetric run with matching thresholds')
        if name=='baseline' and config.get('sampling','uniform')!='uniform':
            raise ValueError('Baseline must use ordinary uniform sampling')
        if architecture is not None and state['model_kwargs']!=architecture:raise ValueError('Model architectures differ')
        if reference_config is not None:
            for key in ('seed','world_size','batch_size','global_batch_size','full_prob','no_level_mask',
                        'space_only','geo_bias','multiscale_skip','axial_depth','local_3d','num_units'):
                if config.get(key)!=reference_config.get(key):raise ValueError(f'Training control differs: {key}')
        reference_config=config
        architecture=state['model_kwargs'];states[name]=(state,folder)
    result={'split_identity':identity,'tail_identity':tid,'independent_test':False,
            'selection':'both best checkpoints selected independently by three-mode mean MSE',
            'evaluation_batch_size':a.batch_size,'masks':{'spatial':100,'variable':101,'level':102}}
    for name,(state,folder) in states.items():
        model=AxialAutoencoder(**state['model_kwargs']).to(device);model.load_state_dict(state['model'])
        metrics=evaluate(model,loader,area,device,('spatial','variable','level'),context)
        result[name]={'checkpoint_sha256':digest(folder/'best.pt'),'best_epoch':state['epoch'],'validation':metrics}
        del model
        print(f'Evaluated {name}, epoch={state["epoch"]}',flush=True)
    changes={}
    for kind in ('spatial','variable','level'):
        b=result['baseline']['validation'][kind];t=result['asym_wind']['validation'][kind]
        row={}
        for key,x,y in [('mse',b['mse'],t['mse']),*[(k,b['wind'][k],t['wind'][k]) for k in ('extreme_vector_rmse_m_s','normal_vector_rmse_m_s','extreme_peak_mae_m_s')]]:
            row[key+'_percent_change']=100*(y/x-1) if x is not None and y is not None and x>0 else None
        bias_before = b['wind']['extreme_peak_bias_m_s']
        bias_after = t['wind']['extreme_peak_bias_m_s']
        row['peak_bias_change_m_s'] = bias_after - bias_before if bias_before is not None and bias_after is not None else None
        row['absolute_peak_bias_change_m_s'] = abs(bias_after) - abs(bias_before) if bias_before is not None and bias_after is not None else None
        changes[kind]=row
    result['asym_wind_vs_baseline']=changes
    a.output.mkdir(parents=True,exist_ok=False);write_json(a.output/'comparison.json',result)
    print(json.dumps(changes,indent=2),flush=True)

if __name__=='__main__':main()
