"""Summarise coverage separately from selection success."""
import sys,json
from pathlib import Path
from collections import Counter
root=Path(sys.argv[1])
summary={}
for name in ('exp2','exp3'):
    rows=[json.loads(line) for line in (root/name/'rsi_decisions.jsonl').read_text().splitlines()]
    if [r['epoch'] for r in rows]!=[10,20,30]:
        raise RuntimeError(f'{name}: expected decisions at epochs 10,20,30')
    slots=[a for r in rows for a in r['slot_audit']]
    valid=sum(r['meta_strategy_update']['valid_candidates'] for r in rows)
    summary[name]=dict(slots=len(slots),sources=dict(Counter(a['accepted_source'] or 'missing' for a in slots)),
        scored=valid,complete=valid==len(slots)==9,
        distinct_nonparent=[r['meta_strategy_update']['distinct_nonparent'] for r in rows],
        decisions=[r['outcome'] for r in rows],multipliers=[r['step_multiplier_after'] for r in rows],
        worker_errors=sum(r['meta_strategy_update']['execution_errors'] for r in rows))
report=json.dumps(summary,indent=2)
print(report)
(root/'pilot_summary.json').write_text(report+'\n')
if any(not item['complete'] for item in summary.values()):
    print("WARNING: incomplete coverage. Inspect slot_audit and worker logs before full training.")
