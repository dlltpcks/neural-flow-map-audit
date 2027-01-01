"""Tabulate the paper from regenerated data. No CUDA needed here.
python reportdata.py RESULT DATA_FOLDER [WAVE_FOLDER_PARENT] [--rotations]
"""
import csv,sys,math,json
from pathlib import Path
import numpy as np
import validate as audit
home=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
def mean(z):return float(np.mean(z))
def jt(x):
    if type(x)==np.ndarray:return x.tolist()
    return x.item()
def record(p,name,v):
    s=json.dumps(v,indent=1,default=jt,allow_nan=False)+'\n'
    z=p/(name+'.json')
    if z.exists():assert read(z)==json.loads(s),z
    else:z.write_text(s)
def exact(a,b):
    # Exact conditional two-sided binomial probabilities, reported on a log scale when necessary.
    n=int(a+b);m=int(min(a,b))
    if n==0:return 0.
    num=2*sum(math.comb(n,i)for i in range(m+1))
    return min(0.,math.log10(num)-n*math.log10(2))
def ci(x):return np.quantile(x,[.025,.975],axis=0)
def listcols(d,keys):return {k:d[k] for k in keys}
def make(root,dest,path=None,rotate=False):
    dest.mkdir(parents=True,exist_ok=True)
    if path is None:path=root
    keymap={'A':'N1L6','J':'N1LE','B':'N1LC','G':'N1GCP'}
    ref=read(home/'train_reference.json');tags=list(ref.keys())
    summary=audit.audit(root,path,rotate)
    audit.check(summary)
    keys=list(keymap);core={};new={};temporal={};paired={};hist={};cubes={};radial={};cuts={};sensitivity={}
    pooled=[];small=[]
    for tag in tags:
        tr=ref[tag];P=read(root/'core'/(tag+'.json'))
        a=read(root/'replication'/tag/'total.json')
        d=read(root/'other'/(tag+'.json'))
        v=read(path/'waves'/(tag+'.json'))
        blocks=[read(root/'replication'/tag/('b%02d.json'%i)) for i in range(64)]
        s=tr['match']
        hist[tag]=dict(match=s,best={k:min(c,key=lambda z:z[1])for k,c in tr['curves'].items()},seed=tr['seed'],order=tr['order'])
        p=a['table'];mask=a['mask']
        pp=p['N1LE']['P']/p['N1L6']['P'];cl=a['cells']['N1LE']
        aa=np.array(cl);n=a['N']
        dec=1e6*(aa[2]-aa[1])/n
        stats=[]
        for j in range(2):
            r=exact(aa[1,j],aa[2,j])
            z=a['paired_p'][j]
            if z:assert abs(math.log10(z)-r)<1e-10
            stats.append(dict(log10p=r,diff=dec[j],ci=a['rate_diff_per_M_ci'][j]))
        paired[tag]=dict(N=n,ratio=pp,ci=a['ratio_ci'],cells=cl,tests=stats,margins=a['max_ref'])
        for letter,k in keymap.items():
            base=tag+letter
            q=P['rows'][k]
            z=d['models'][k]
            b=read(root/'polynomial'/(tag+'_'+k)/'score.json')
            w=v['rows'][k];wc=w['mask'];wi=w['interactions'];wt=w['triad']
            row={u:q[u]for u in ['P','V','outside','K','Z','share','local','cross','motion','QsumErr','fresh_P','local_only_E','neg_cross_E']}
            row.update(probe=z['scores'],precision=z['precision'],regroup=z['regroup'])
            core[base]=row
            poly=dict(scores=b['scores'],I={},oracle={},maximum={})
            for deg in ('3','7'):
                gates=[h[deg]for h in b['gate'].values()]
                poly['I'][deg]=[h['I'] for h in gates]
                poly['oracle'][deg]=min(h['target']for h in gates)
                poly['maximum'][deg]=max(abs(m) for h in gates for m in h['random'])
            cubes[base]=poly
            for suffix in ('','_0','_2','_cap'):
                if k+suffix in p:
                    t=p[k+suffix]
                    new[base+suffix]=t
                    pooled.append(dict(tag=tag,fit=letter,arm=suffix[1:]or 'raw',P=t['P'],N=t['size'],K=t['n'][0],Z=t['n'][1],K_projected=t['projectedK']))
            for suffix in ('','_learned','_physical','_terminal'):
                t=mask[k+suffix]
                small.append(dict(tag=tag,fit=letter,arm=suffix[1:]or 'raw',P=t['P'],N=t['n'],K=t['signs'][0],Z=t['signs'][1],P_projected=t['Ppr']))
            cuts[base]=dict(hit=wc['overlap'],roc=wc['roc'],weak_test=wc['weak'],phys_test=wc['phys'],orig=wc['P'],
                supported=wc['supported'],better=wc['better'],triad=wt,split=listcols(wi,['all','active','quiet','over','controls']),
                new={u or '_raw':mask[k+u]for u in ('','_learned','_physical','_terminal')})
            if k!='N1LC':
                r=read(root/'radial'/(tag+'_'+k+'.json'))
                radial[base]=listcols(r,['I','counts','alpha','beta','methods'])
            t=read(root/'stress'/(tag+'_'+k)/'total.json')
            temporal[base]=listcols(t,['actual','fp','fn','pair','union'])
            if k!='N1LC':
                t=read(root/'dose'/(tag+'_'+k)/'total.json')
                temporal[base]['dose']=listcols(t,['actual','fp','fn','I','doses','pair'])
        # Secondary paired comparisons on the new sample. Width is conditional on the frozen weights.
        # 10,000 resamples of 64 intact blocks. Scope differs from the primary observed-count test.
        rng=np.random.default_rng(310204810+int(tag[-1]))
        ix=rng.integers(64,size=(10000,64))
        for u in ('A','J','G'):
            k=keymap[u];e=np.array([[b['table'][k+j]['err'] for j in ('','_0','_2','_cap')]for b in blocks])
            m=np.array([[b['table'][k+j]['n']for j in ('','_0','_2','_cap')]for b in blocks])
            s=e[ix].sum(1);diff=(m[:,1:]-m[:,:1])
            sensitivity[tag+u]=dict(ratio=ci(np.sqrt(s[:,1:]/s[:,:1])),rates=ci(diff[ix].sum(1)*1e6/n))
    record(dest,'values',dict(mapping=keymap,cohorts=tags,core=core,polynomial=cubes,fresh=new,temporal=temporal,paired=paired,
             mask=cuts,radial=radial,history=hist,sensitivity=sensitivity))
    record(dest,'audit',summary)
    tables={'replication':pooled,'pair_filter':small}
    tables['parents']=[dict(tag=z[:3],fit=z[3:],**listcols(v,['P','V','outside','K','Z','fresh_P','local','cross','QsumErr']),
                     **{'Qshare'+str(i+1):s for i,s in enumerate(v['share'])})for z,v in core.items()]
    tx=[]
    for z,b in cubes.items():
        for k,y in b['scores'].items():tx.append(dict(tag=z[:3],fit=z[3:],calculator=k,C=y['C'],E=y['E'],high=y.get('high'),Imax=max(b['I'].get(k[1:],[0]))if k in ('y3','y7')else None))
    tables['polynomial']=tx
    tables['paired']=[dict(tag=t,metric=h,N=b['N'],only_A=b['cells'][1][j],only_J=b['cells'][2][j],both=b['cells'][3][j],
                 diff_per_million=b['tests'][j]['diff'],lo=b['tests'][j]['ci'][0],hi=b['tests'][j]['ci'][1],
                 log10p=b['tests'][j]['log10p'],JP_AP=b['ratio'],loP=b['ci'][0],hiP=b['ci'][1])for t,b in paired.items()for j,h in enumerate(('K','Z'))]
    if rotate:
        tx=[]
        for f in sorted((root/'surgery').glob('*/*.json')):
            a=read(f);k={b:a for a,b in keymap.items()}|{'N3FC':'J64'}
            for i,t in enumerate(a['records']):
                tx.append(dict(tag=a['tag'],fit=k[a['parent']],arm=a['mode'],word=i,sites=' '.join(map(str,a['rows'])),
                    budget=a['level'],passed=t['valid'],matched=t['matched'],word_hit=t['success'],strict=t['strict'],full=t['full2'],
                    max_loss=max(t['hi']),I3=t['I3'],smallest_signed=float((np.array(t['target'])*np.array(t['signed'])).min()),**t['checks']))
        tables['rotations']=tx
    for n,rows in tables.items():
        f=dest/(n+'.csv')
        if f.exists():
            with f.open() as h:assert list(csv.DictReader(h))==[{k:str(v) if v is not None else ''for k,v in r.items()}for r in rows]
        else:
            with f.open('x',newline='')as h:
                w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('paired rows',len(pooled),'fits',len(core),'columns',list(tables))
if __name__=='__main__':
    args=[v for v in sys.argv[1:]if not v.startswith('--')]
    make(*[Path(q)for q in args],rotate='--rotations'in sys.argv)
