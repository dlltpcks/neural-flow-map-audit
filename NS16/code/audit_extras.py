"""Cross-check the supplemental ledgers using only Python and NumPy. Does not refit models."""
import csv,sys,json,math,hashlib
from pathlib import Path
import numpy as np
home=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def csvread(p):
    with p.open(newline='')as f:return list(csv.DictReader(f))
def close(a,b,tol=1e-8):
    assert np.allclose(a,b,rtol=tol,atol=tol), (a,b)
def run(src,nums,history=False):
    old=read(home/'historical.json');index=read(home/'scale_reference.json')
    unique=set();items={}
    for n,keys in (('prior',old),('scale',index)):
        items[n]=[]
        for name,r in keys.items():
            q=read(src/n/(name+'.json'));obs=q['score']
            assert q['arrays']==r['sha256'] and q['run']==name and q['kind']==r['kind']
            unique.add(q['source'])
            for k,v in r['reference'].items():
                close(obs[k],v,1e-7)
                if k in ('counts','bad2','bad3','bad7'):assert obs[k]==v
            items[n].append(q)
    assert len(old)==46 and len(index)==105 and len(unique)==130,len(unique)
    for filename,n in (('earlier','prior'),('scale','scale')):
        summary=read(nums/(filename+'.json'))
        for k,row in summary.items():
            pts=[q for q in items[n]if q['kind']==k]
            assert len(pts)==(21 if n=='scale'else row['n'])
            avg=row['mean'if n=='scale'else 'average']
            for j in ('P','C3','C7','E3','E7'):
                close(np.mean([q['score'][j]for q in pts]),avg[j],1e-7)
    rows=csvread(src/'signs'/'S01.csv');rep=read(src/'signs'/'S01.json')
    assert rep['passed']==rep['coverage']==rep['strict']==len(rows)==256
    assert rep['parent']==old['oldS01']['sha256']
    assert [int(x['order'])for x in rows]==list(range(256))
    for x in rows:
        assert float(x['margin'])>1.e-9 and x['strict']=='True'
        assert max(float(x[k])for k in ['individual','pooled','lin','source','full1','full2','const','full0','project2'])<=1.e-7
        assert max(float(x[k])for k in ['sv','gram','orth'])<1.e-10
        assert abs(float(x['budget'])/.0075-1)<1.e-5
    for k,v in rep['maxima'].items():close(max(float(x[k])for x in rows),v,1e-15)
    reader=read(home/'inverse_reference.json')
    groups=read(nums/'inverse.json'); data=[]
    for k,ref in reader.items():
        z=read(src/'inverse'/(k+'.json'))
        assert z['probe_hash']==ref['input_hash']and z['holdout_hash']==ref['fields']
        assert max(z['cubic_discrepancy'],z['output_discrepancy'])<1e-7
        assert len(z['scores'])==20
        for row in z['scores']:
            q=ref['methods'][row['lab']]['errors'][row['word']]
            assert row['key']==k and row['signs']==1 and row['drift']<1.e-7 and row['margin_difference']<1.e-8
            close([row['weight'],row['change'],row['projection']],[q[j] for j in ('weight','change','projected')],1e-7)
        data+=z['scores']
    for lab in groups:
        pts=[d for d in data if d['lab']==lab]
        assert len(pts)==len({(r['key'],r['word'])for r in pts})==20
        for j in ('weight','change','projection'):close(max(d[j]for d in pts),groups[lab][j],1.e-7)
    print('Earlier checkpoints',len(unique),'complete target replay',len(rows),'inverse cases x settings',len(data))
    if history:return
    for tag in ('S02','S03','S04'):
        q=read(src/'heads'/(tag+'.json'))
        assert q['rechecked']==40 and len(q['records'])==88 and q['max_gap']<1.e-9
        for x in q['records']:
            assert x['Q']<=x['bound']+1.e-12 and x['Qon']<1.e-7
            close(math.hypot(x['Qon'],x['Qoff']),x['Q'],1.e-12)
        for k in ('N1L6','N1LE','N1LC','N1GCP'):
            s=read(src/'polynomial'/(tag+'_'+k)/'score.json')
            seal=read(src/'polynomial'/(tag+'_'+k)/'commit.json')
            assert seal['script']==hashlib.sha256((home/'standalone.py').read_bytes()).hexdigest()
            assert seal['utc']<=s['reference_time'] and len(s['gate'])==4
            for v in s['gate'].values():
                for h in ('3','7'):
                    r=v[h];assert r['passes']and r['I']<=.1 and r['cos']>.99 and r['frac']<.05
                    assert abs(1-r['target'])<min(abs(1-t)for t in r['random'])
    print('Readout checks and 96/96 recorded layer comparisons verified.')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),'--history'in sys.argv)
