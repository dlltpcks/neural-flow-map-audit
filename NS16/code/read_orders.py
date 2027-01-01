"""Check the individual witness records and tabulate the 2-by-2 local-order experiment."""
import math,hashlib,csv,json,sys
from pathlib import Path
code=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def report(root,out):
    tags=['S02','S03','S04'];tab={};rows=[];repeats=0;diff=0;drift=0
    for tag in tags:
        d=read(root/'orders'/(tag+'.json'))
        assert d['tag']==tag and len(d['records'])==64
        for k,p in [('kernel','flows.py'),('driver','orders.py'),('design','design.json')]:
            assert d['stamp'][k]==sha(code/p)
        assert d['alternative']==sha(code/'margins.py')and d['plan']==sha(code/'orders_plan.md')
        old=read(root/'margins'/(tag+'.json'))['blocks']
        for i,h in enumerate(d['records']):
            assert h['seed']==old[i]['seed']==4876100000+1000*int(tag[1:])+i
            assert h['source']==old[i]['sha_draw'] and h['b']==i and h['step']>0
            assert set(h['pairs'])=={'A','J'}
            for fit,rec in h['pairs'].items():
                assert set(rec['counts'])==set(rec['masks'])=={'P','C','T','CT'}
                assert all(0<=v<=8192 for pair in rec['counts'].values()for v in pair)
                for k,suf in [('P',''),('CT','0')]:
                    m=old[i]['choices'][fit+suf]
                    assert rec['counts'][k]==m['counts']and rec['masks'][k]==m['digest']
                for k in ('C','T'):
                    u=rec['recheck'][k];repeats+=1
                    n=sum(u['err']);diff+=n
                    assert (u['hash']==rec['masks'][k])==(n==0)
                    drift=max(drift,u['peak_ratio'])
                for cmp in ('C_CT','T_P','CT_P','C_P','T_CT'):
                    a,b=cmp.split('_')
                    for j in (0,1):
                        extra,miss=rec[cmp][0][j],rec[cmp][1][j]
                        assert rec['counts'][a][j]-extra==rec['counts'][b][j]-miss>=0
                        assert extra>=0 and miss>=0
        for f in ('A','J'):
            seq=[x['pairs'][f]for x in d['records']]
            raw={k:math.fsum(x['norms'][k]for x in seq)for k in seq[0]['norms']}
            step=math.fsum(r['step']for r in d['records'])
            vals={k:math.sqrt(raw['mse_'+k]/step)for k in ('P','C','T','CT')}
            rel={k:math.sqrt(raw[k]/raw['CT'])for k in ('C','T','mix','Tnear','D')}
            rel['I_C']=math.sqrt(raw['DerrC']/raw['C'])
            rel['I_CT']=math.sqrt(raw['DerrCT']/raw['CT'])
            rel['I_T']=1. if raw['T']>0 else None # third-order displacement forecast for removing T is zero
            totals={k:[sum(x['counts'][k][j]for x in seq)for j in (0,1)]for k in vals}
            discord={k:[[sum(x[k][s][j]for x in seq)for j in (0,1)]for s in (0,1)]for k in ('C_CT','T_P','CT_P','C_P','T_CT')}
            tab[tag+f]=dict(P=vals,relative=rel,counts=totals,differences=discord,ss=raw,stepss=step)
            for k in vals:
                rows.append(dict(run=tag,fit=f,removed=k,draws=524288,P=vals[k],K=totals[k][0],Z=totals[k][1],
                    displacement_rel_to_both=(0. if k=='P'else math.sqrt(raw[k]/raw['CT'])),
                    mixed_rel_to_both=rel['mix'],prediction_error=rel.get('I_'+k,'')))
    byfit={}
    for f in ('A','J'):
        u=[tab[tag+f]for tag in tags]
        byfit[f]=dict(P={k:math.fsum(h['P'][k]for h in u)/len(u)for k in vals},
            counts={k:[sum(h['counts'][k][j]for h in u)for j in (0,1)]for k in totals},
            discordant={k:[sum(h['differences'][k][s][j]for h in u for s in (0,1))for j in (0,1)]for k in discord},
            maximum={k:max(h['relative'][k]for h in u)for k in rel})
        print(f,byfit[f])
    print('Novel single deletions double-checked',repeats,'flag differences',diff,'peak diagnostic drift',drift)
    assert repeats==768
    result=dict(groups=byfit,runs=tab,rechecked=repeats,different=diff,drift=drift)
    out.mkdir(exist_ok=True,parents=True)
    with (out/'orders.json').open('x')as h:json.dump(result,h,indent=1,allow_nan=False)
    with (out/'orders.csv').open('x',newline='')as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':report(Path(sys.argv[1]),Path(sys.argv[2]))
