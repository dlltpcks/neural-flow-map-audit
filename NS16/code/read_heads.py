"""Output-space decomposition of edited maps, including crossed heads."""
import json,sys
from pathlib import Path
from finalcheck import table,record
from statistics import mean
def export(results,path):
    base=results/'heads'
    total={};rows=[];swaps=[]
    for tag in ('S02','S03','S04'):
        q=json.loads((base/(tag+'.json')).read_text())
        assert q['rechecked']==40 and q['max_gap']<1.e-9 and len(q['records'])==88
        rows+=q['records']
        r=q['swap']
        swaps.append(dict(tag=tag,**dict(zip(['J','J64head','J64hidden','J64'],r['test'])),
            **{k:v for k,v in r.items() if k!='test'}))
    snap={'cross':{k:mean(r[k]for r in swaps)for k in swaps[0]if k!='tag'}}
    for fit in sorted({r['fit']for r in rows}):
        data=[r for r in rows if r['fit']==fit]
        assert len(data) in (24,60)
        total[fit]=dict(n=len(data),within=sum(d['within']for d in data),sufficient=sum(d['bound_sufficient']for d in data),
            max_q=max(r['Q']for r in data),max_on=max(r['Qon']for r in data),
            max_off=max(r['Qoff']for r in data),min_off=min(r['Qoff']for r in data),
            mean_head=mean(r['head_outside']for r in data))
    snap['head']=total
    path.mkdir(exist_ok=True,parents=True)
    table(path/'heads.csv',rows)
    table(path/'swaps.csv',swaps)
    record(path/'heads.json',snap)
    print(json.dumps(snap))
if __name__=='__main__':export(Path(sys.argv[1]),Path(sys.argv[2]))
