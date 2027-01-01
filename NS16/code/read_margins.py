"""Verify individual positive row identifiers and tabulate sensitivity, all inputs retained."""
from pathlib import Path
import numpy as np,sys,hashlib,json,csv,io
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def write(path,content):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():assert path.read_text()==content,path
    else:
        with path.open('x',newline='',encoding='utf8')as h:h.write(content)
names={'A':'N1L6','J':'N1LE','B':'N1LC','G':'N1GCP'}
choices=['A','J','B','G','A0','J0','A2','J2']
tags=['S02','S03','S04']
cuts=[0,1,10,50,100]
def calc(src,out,no_stream):
    points={};near={};n=0;ns=0;bad=[];failed=[];pairs=[];groups=[];obs={}
    for tag in tags:
        base=src/'margins'/tag;ledger=read(base.with_suffix('.json'))
        assert ledger['file']==sha(base.with_suffix('.npz')) and ledger['tag']==tag
        assert ledger['driver']==sha(root/'margins.py')and ledger['panel']==sha(root/'design.json')
        with np.load(base.with_suffix('.npz'),allow_pickle=False)as z:
            store={k:z[k]for k in z.files}
        bits={}
        for c in choices:
            bits[c]=np.zeros((524288,2),bool)
            for col,m in enumerate('KZ'):
                d=store[c+'_'+m]
                assert len(d)==0 or (np.all(d[:,1]>0)and np.isfinite(d).all()and np.all(np.diff(d[:,0])>=1))
                i=d[:,0].astype(int);assert np.all(i==d[:,0])and np.all((0<=i)&(i<len(bits[c])))
                bits[c][i,col]=True
                points[tag,c,m]=d
                near[tag,c,m]=min(r['choices'][c]['nearest'][col]for r in ledger['blocks'])
        assert len(ledger['blocks'])==64
        for i,bl in enumerate(ledger['blocks']):
            f='b%02d.json'%i;a=read(src/'replication'/tag/f)
            assert a['seed']==bl['seed']==4876100000+1000*int(tag[1:])+i and bl['block']==i and a['sha_draw']==bl['sha_draw']
            for c in choices:
                q=bl['choices'][c]
                arr=bits[c][8192*i:8192*(i+1)]
                assert arr.sum(0).tolist()==q['counts']and q['digest']==hashlib.sha256(np.packbits(arr,axis=0).tobytes()).hexdigest()
                code=names[c[0]]+('_'+c[1:]if len(c)==2 else '')
                assert q['ref']==a['table'][code]['n']
                if q['ref']!=q['counts']:bad.append([tag,c,i])
                n+=1
                if len(c)==1 and not no_stream:
                    r=read(src/'stream'/(tag+'_'+code)/f)
                    if r['actual_bits']!=q['digest']:failed.append([tag,c,i])
                    ns+=1
    for key in tags+['all']:
        idx=[key]if key!='all'else tags
        for m in 'KZ':
            for c in choices:
                d=np.concatenate([points[tag,c,m]for tag in idx])
                top=None
                if len(d):
                    peak=float(np.max(d[:,1]))
                    for tag in idx:
                        q=points[tag,c,m]
                        if len(q)and q[:,1].max()==peak:
                            row=int(q[q[:,1].argmax(),0]);top=[tag,row//8192,row%8192];break
                entry=dict(run=key,fit=c,outcome=m,observations=524288*len(idx),
                           nearest=min(near[tag,c,m]for tag in idx),
                           median=float(np.median(d[:,1]))if len(d)else None,
                           maximum=float(np.max(d[:,1]))if len(d)else None,
                           peak_row='/'.join(map(str,top)) if top else '')
                for k in cuts:
                    entry['above'+str(k)]=int((d[:,1]>k).sum())
                groups.append(entry)
                if key=='all':obs[c+'_'+m]=entry
            for s in ('','0','2'):
                for k in cuts:
                    def active(c):
                        return {(tag,int(i))for tag in idx for i,v in points[tag,c+s,m] if v>k}
                    a=active('A');j=active('J')
                    pairs.append(dict(run=key,outcome=m,r=s or '1',ppm=k,
                       A_only=len(a-j),J_only=len(j-a),both=len(j&a),neither=524288*len(idx)-len(a|j)))
    for name,rows in [('severity',groups),('thresholds',pairs)]:
        f=io.StringIO();w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
        write(out/(name+'.csv'),f.getvalue())
    report=dict(blocks=n,different_counts=bad,bitmaps=ns,different_bitmaps=failed,overall=obs)
    print('All blocks',n,'count differences',len(bad),'CPU bitmaps',ns,'different bitmaps',len(failed))
    write(out/'severity.json',json.dumps(report,indent=1,allow_nan=False)+'\n')
    return report
if __name__=='__main__':calc(Path(sys.argv[1]),Path(sys.argv[2]),'--no-stream'in sys.argv)
