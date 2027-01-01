"""Audit forecast digests and tabulate conditional order tests on the fixed subset."""
from pathlib import Path
from datetime import datetime
import json,sys,math,csv,hashlib
code=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def report(src,dst):
    design=read(code/'design.json');rows=[];traces={}
    for tag in ('S02','S03','S04'):
        first=read(src/'orders'/(tag+'.json'))['records'][0]
        for k,m in [('A','N1L6'),('J','N1LE')]:
            loc=src/'tail_test'/(tag+'_'+k)
            a=read(loc/'commit.json');b=read(loc/'scores.json')
            assert sha(loc/'commit.json')==b['commit']
            assert datetime.fromisoformat(a['utc'])<=datetime.fromisoformat(b['reference_time'])
            assert a['name']==k and a['tag']==tag and a['fields']==2048
            assert a['source']==first['source']and a['seed']==first['seed']
            assert sha(code/'tail_plan.md')==a['plan']
            assert a['weights']==design[tag]['models'][m]['sha256']
            assert set(a['files'])=={'x.npy','compiled.npz','shift.npy'}
            assert all(len(v)==64 and int(v,16)>0 for v in a['files'].values())
            assert set(a['code'])==set('orders flows margins tail_test tailworker standalone compile_and_test'.split())
            for q,h in a['code'].items():assert sha(code/(q+'.py'))==h
            assert set(b['data'])=={'C','T','CT'}
            assert all(s==1. for s in [b['data']['T']['I'][0],b['data']['T']['I_alt'][0]])
            for q,d in b['data'].items():
                assert d['norm']>0 and all(math.isfinite(v)and v>=0 for v in d['I']+d['I_alt'])
                rows.append(dict(tag=tag,fit=k,setting=q,n=a['fields'],norm=d['norm'],relative_drift=d['drift'],
                           **{f'{p}{i}':v for p in ['I','I_alt']for i,v in zip((3,5,7),d[p],strict=True)}))
            traces[tag+k]=a['files']
    summaries={}
    for q in ('C','T','CT'):
        subset=[item for item in rows if item['setting']==q]
        summaries[q]={c:max(d[c]for d in subset)for c in ('relative_drift','I3','I5','I7','I_alt3','I_alt5','I_alt7')}
        print(q,summaries[q])
    dst.mkdir(exist_ok=True,parents=True)
    with (dst/'tail_test.csv').open('x',newline='')as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    with (dst/'tail_test.json').open('x')as h:
        json.dump(dict(maxima=summaries,traces=traces),h,allow_nan=False,indent=1)
if __name__=='__main__':report(Path(sys.argv[1]),Path(sys.argv[2]))
