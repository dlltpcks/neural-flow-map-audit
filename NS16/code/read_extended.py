"""Assess all recorded positive margins and one negative control per block."""
from pathlib import Path
import numpy as np
import sys,math,hashlib,json
base=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def total(src,dst):
    design=read(base/'design.json')
    tab={}
    n=0;miss=0;controls=0;changed=0
    maxerr=0;minpos=math.inf;maxinput=0
    for tag,d in design.items():
        f=src/'margins'/(tag+'.npz')
        arr=np.load(f,allow_pickle=False)
        for code,k in zip('AJBG',('N1L6','N1LE','N1LC','N1GCP')):
            z=read(src/'extended'/(tag+'_'+code+'.json'))
            assert z['tag']==tag and z['fit']==code and sha(f)==z['source']and z['parent']==d['models'][k]['sha256']
            assert z['plan']==sha(base/'extended_plan.md')and z['script']==sha(base/'extended.py')
            assert z['bits']>=64 and z['max_input']<3
            maxinput=max(maxinput,z['max_input'])
            items=z['measurements'];assert len(set(r['row']for r in items))==len(items)
            neg=set(r['row']for r in items if r['ref']==[None,None])
            assert len(neg)==64 and {i//8192 for i in neg}==set(range(64))
            observed=0;failed=0;err=0;bad=0
            for j,measure in enumerate('KZ'):
                ref=dict(arr[code+'_'+measure])
                assert ref=={r['row']:r['ref'][j]for r in items if r['ref'][j]!=None}
                for r in items:
                    v=r['score'][j];old=r['ref'][j]
                    assert math.isfinite(v)
                    if old!=None:
                        minpos=min(minpos,old)
                        err=max(err,abs(old-v));observed+=1;failed+=int(v<=0)
                    elif v>0:bad+=1
            tab[tag+'_'+code]=dict(evaluations=len(items),observed=observed,missed=failed,unexpected=bad,delta=err,bits=z['bits'])
            n+=observed;miss+=failed;changed+=bad;controls+=len(neg)
            maxerr=max(maxerr,err)
        arr.close()
    result=dict(rows=sum(k['evaluations']for k in tab.values()),positive=n,miss=miss,unexpected=changed,
          controls=controls,max_abs_ppm=maxerr,min_ppm=minpos,max_preactivation=maxinput,details=tab)
    print({k:v for k,v in result.items()if k!='details'})
    dst.mkdir(exist_ok=True,parents=True)
    with (dst/'extended.json').open('x')as h:json.dump(result,h,indent=1,allow_nan=False)
    assert miss==changed==0
if __name__=='__main__':total(Path(sys.argv[1]),Path(sys.argv[2]))
