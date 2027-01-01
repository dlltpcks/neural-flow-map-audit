"""Audit the same six sensitivity tests with the extended numerical forward path."""
from pathlib import Path
import math,json,csv,sys,hashlib
base=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def report(reference,other,dst):
    rows=[]
    for tag in ('S02','S03','S04'):
        for k in 'AJ':
            key=tag+'_'+k
            orig=reference/'tail_test'/key
            data=read(other/'tail_precision'/(key+'.json'))
            c=read(orig/'commit.json')
            B=read(orig/'scores.json')['data']['T']
            assert data['commit']==sha(orig/'commit.json') and data['n']==c['fields']==2048
            assert data['precision']==sha(base/'extended.py')and data['stamp']['driver']==sha(base/'tail_precision.py')
            assert data['stamp']['kernel']==sha(base/'flows.py') and data['stamp']['design']==sha(base/'design.json')
            assert data['bits']>=64 and 0<data['peak']<3 and data['norm']>0
            assert all(data['identity'].values()) and data['files']==c['files']
            a,b=data['drift']
            assert data['I'][0]==1.
            # Triangle inequalities relate two nonlinear readings and one archived polynomial prediction.
            ratio=B['norm']/data['norm']
            assert abs(ratio-1)<=a+1.e-12
            assert abs(B['drift']*ratio-a)<=b+1.e-12 and B['drift']*ratio<=a+b+1.e-12
            for v,w in zip(data['I'],B['I'],strict=True):assert abs(v-w*ratio)<=a+1.e-12
            rows.append(dict(tag=tag,fit=k,n=data['n'],drift=a,drift_alternate=b,
                        I3=data['I'][0],I5=data['I'][1],I7=data['I'][2],peak=data['peak']))
    dst.mkdir(parents=True,exist_ok=True)
    maxima={k:max(row[k]for row in rows)for k in ['I3','I5','I7','drift','drift_alternate','peak']}
    with (dst/'tail_precision.json').open('x')as h:
        json.dump(dict(rows=rows,maxima=maxima),h,indent=1,allow_nan=False)
    print('Maximum ratios using the extended forward path',maxima)
if __name__=='__main__':report(*map(Path,sys.argv[1:]))
