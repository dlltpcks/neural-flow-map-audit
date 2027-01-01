from pathlib import Path
import sys,json,numpy as np,csv
def read(p):return json.loads(p.read_text())
def tab(root,out):
    a=[]
    for p in sorted((root/'collateral').glob('*.json')):
        tag,k=p.stem.split('_')
        for m,b in read(p)['arms'].items():
            spec=read(root/'surgery'/p.stem/(m+'.json'))['records']
            for i,v in enumerate(b):
                t=spec[i]
                assert v['joint']==int(t['success'])
                assert np.array_equal(v['directions'],np.array(t['signed'])>0.)
                a.append(dict(tag=tag,key=k,arm=m,word=i,success=v['joint'],loss_pct=100*v['held_mean'],within=v['within'],
                  max_loss_pct=100*v['held_max'],drift=100*v['change'],moved=v['moved'],
                  I2=v['I']['2'],I3=v['I']['3'],I7=v['I']['7'],
                  miss3=v['misread']['3'],miss7=v['misread']['7'],motion_miss3=v['flips']['3'],motion_miss7=v['flips']['7']))
    assert len(a)==264
    with (out/'collateral.csv').open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]))
        w.writeheader();w.writerows(a)
    for m in (None,'chain','abs','near','far','common'):
        b=[v for v in a if not m or v['arm']==m]
        print(m,len(b),'I',*[f"{max(v[x]for v in b):.5g}"for x in ('I2','I3','I7')],'miss',*[sum(v[x]for v in b)for x in ('miss3','miss7','motion_miss3','motion_miss7')],'protected',max(v['within']for v in b),'P%',round(max(abs(v['drift'])for v in b),6),'loss%',round(float(np.median([v['loss_pct']for v in b])),5))
if __name__=='__main__':tab(*map(Path,sys.argv[1:]))
