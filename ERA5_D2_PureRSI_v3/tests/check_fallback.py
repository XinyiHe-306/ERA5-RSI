"""Run from project root with python tests/check_fallback.py. CPU only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from meta_improver import synthesize_compositional_harness_code as gen, OPERATOR_FAMILIES
from self_verifier import SelfEvolvingVerifier
torch.set_num_threads(1)
args=[np.zeros(44,'f'),np.ones(44,'f')*3,np.full((12,45,57),7,'f'),np.linspace(28,17,45,dtype='f')]
from meta_improver import MetaImprover
from pathlib import Path
from harness_sandbox import LoadedHarness
seed=Path('harnesses/gen0_seed_harness.py').read_text()
for meta,n in [(True,15),(False,12)]:
 m=MetaImprover(backend="local_hf")
 m._call_local_hf=lambda prompt: 'invalid'
 count=0
 for g in range(1,n+1):
  props=m.propose_candidates(g,3,seed,LoadedHarness(seed).meta,{},SelfEvolvingVerifier(),*args,enable_meta_evolution=meta)
  count+=len(props)
  assert len(props)==3 and all(p['source_backend']=='local_hf->ast_fallback' for p in props)
  assert len(m.slot_audit)==3 and all(len(a['attempts'])>=3 for a in m.slot_audit)
 print(meta,count,n*3)

