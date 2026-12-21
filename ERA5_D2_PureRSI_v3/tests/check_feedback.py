from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from meta_improver import MetaImprover
ctrl=dict(is_control=True,status='ok',harness_sha256='ctrl')
a=dict(is_control=False,status='ok',branch_id='a',operators=['vector_cosine_alignment'],decision=dict(composite_gain=-.1,accepted=False))
b=dict(a,branch_id='b')
bad=dict(a,status='aborted')
m=MetaImprover()
def run(items,win=ctrl,enabled=True):
    return m.update_meta_strategy(1,{},win,[ctrl]+items,[],enabled)['outcome']
assert run([])=='NO_CANDIDATE' and run([bad])=='EXEC_ERROR'
assert not m.archive and m.weight_step_multiplier==1.6
assert run([a,b])=='REJECT' and m.consecutive_no_improve==1
run([]);run([a,b]);run([a,bad]);run([a,a])
assert m.weight_step_multiplier==1.6 and m.consecutive_no_improve==0
run([a,b]);run([a,b])
assert 1.26<m.weight_step_multiplier<1.27
win=dict(a,wind_weight=.016,decision=dict(composite_gain=.01,accepted=True))
assert run([win],win)=='ACCEPT'
m=MetaImprover()
for i in range(3):run([a,b],ctrl,False)
assert m.weight_step_multiplier==1.6 and all(not v['trials'] for v in m.operator_stats.values())
print("Feedback cases passed")
