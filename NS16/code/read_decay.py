"""Summarize the extra necessary-condition check for every fixed fit."""
import json,math,sys,hashlib,csv,io
from pathlib import Path
base=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(src,dst):
    threshold=math.exp(-2*.0025*.01)
    tags=['S02','S03','S04'];keys=['A','J','B','G','A0','J0','A2','J2']
    groups={k:{} for k in keys}
    ref={};drift=0;near=100;npairs=0
    for tag in tags:
        r=read(src/'decay'/(tag+'.json'))
        assert r['tag']==tag and len(r['blocks'])==64 and abs(threshold-r['limit'])<1e-15
        assert r['stamp']['driver']==sha(base/'decay.py') and r['stamp']['kernel']==sha(base/'flows.py')
        assert r['stamp']['design']==sha(base/'design.json')and r['alt']==sha(base/'margins.py')
        assert r['plan']==sha(base/'decay_plan.md')
        records=read(src/'margins'/(tag+'.json'))['blocks']
        for i,h in enumerate(r['blocks']):
            rep=read(src/'replication'/tag/('b%02d.json'%i))
            assert h['seed']==rep['seed']==records[i]['seed']==4876100000+int(tag[1:])*1000+i
            assert h['max_ref']==rep['sim_max'] and len(h['max_ref'])==2
            assert set(h['settings'])==set(keys)
            for k,a in h['settings'].items():
                ref0=records[i]['choices'][k]
                assert a['positive']==a['positive2']==ref0['counts']
                assert a['hashes'][0]==a['hashes'][1]==a['ref_positive']==ref0['digest']
                assert a['hashes'][2]==a['hashes'][3]and a['decay']==a['decay2']
                assert not any(a['positive_diff']+a['bound_diff'])
                assert all(0<=a['positive'][j]<=a['decay'][j]<=8192 for j in (0,1))
                drift=max(drift,*a['max_drift']);near=min(near,*a['min_gap'])
                npairs+=1
        ref[tag]=[max(z['max_ref'][j]for z in r['blocks'])for j in range(2)]
        for k in keys:
            groups[k][tag]={metric:[sum(b['settings'][k][metric][j]for b in r['blocks'])for j in range(2)]for metric in ('positive','decay')}
    assert npairs==1536
    rows=[]
    for k in keys:
        groups[k]['all']={metric:[sum(groups[k][t][metric][j]for t in tags)for j in range(2)] for metric in ('positive','decay')}
        for t,d in groups[k].items():
            for j,q in enumerate('KZ'):
                rows.append(dict(fit=k,run=t,channel=q,draws=(3 if t=='all'else 1)*524288,
                   positive=d['positive'][j],slow_or_positive=d['decay'][j],slow_only=d['decay'][j]-d['positive'][j]))
    ans=dict(bound=threshold,minimum_decrease_ppm=-1e6*math.expm1(-.00005),worst_solver_ppm={t:[x*1e6 for x in v]for t,v in ref.items()},
          blocks=npairs,groups=groups,max_abs_drift=drift,min_abs_gap=near)
    dst.mkdir(exist_ok=True,parents=True)
    with (dst/'decay.json').open('x')as h:json.dump(ans,h,allow_nan=False,indent=1)
    with (dst/'decay.csv').open('x',newline='')as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print('Floor',ans['minimum_decrease_ppm'],'ppm',ans['worst_solver_ppm'],'drift',drift,'gap',near)
    for k,h in groups.items():print(k,*[h[t]['decay']for t in tags],h['all'])
if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]))
