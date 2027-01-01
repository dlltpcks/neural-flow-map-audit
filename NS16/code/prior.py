"""Optional retrospective replay of the older 26 alternating and 20 earlier jointly trained maps.
Usage: python prior.py NS16_earlier.zip RESULTS [oldS01 ...]
Frozen checkpoints only. These comparisons are descriptive and overlap with the main training cohorts.
"""
from flows import *
from training import draw as training_draw, pairs
import gc,zipfile,io,time
from finalcheck import record,table,digest
def coeffs(g,part):
    n=g['split'][part];w=(g['omit4'] and part in ('train','val'))
    c=training_draw(g['pop'],g['seed'][part],n+(4000 if w else 0))
    if w:
        col=[pairs.index(m)for m in [(1,1),(2,-1),(1,-1),(2,1)]]
        c=c[~(np.abs(c[:,col])>0).all(1)][:n];assert len(c)==n
    return c
def dataset(f,d,s):
    c=coeffs(f.desc,s)
    test=d['testdata'][s]
    assert len(c)==test['n']and digest(c)==test['coeff']
    x,y=f.inputs(c),f.truth(c)
    # The archived checksums exclude the fixed sensor permutation.
    inv=th.argsort(f.cols)
    same=[digest(host(u[:,inv]))==test[n]for u,n in ((x,'x'),(y,'y'))]
    return x,y,same
def fit_linear(f,d,x,y):
    tr,ts,equality=dataset(f,d,'train')
    v=tr@f.V.T;center=v.mean(0)
    a=v-center;b=ts.mean(0)
    reg=th.linalg.solve(a.T@a,a.T@(ts-b))
    return rel((x@f.V.T-center)@reg+b-y,y-x),equality
def reader(z,d):
    buf=z.read(d['file']);assert hashlib.sha256(buf).hexdigest()==d['sha256']
    m=Map.__new__(Map)
    with np.load(io.BytesIO(buf),allow_pickle=False)as c:
        m.s=float(c['unit'])
        m.W=[T(c['w'+str(i)]).double()for i in range(5)]
        m.b=[T(c['b'+str(i)]).double()for i in range(5)]
        m.origin()
    return m
def score(z,key,d):
    tag=d['tag']
    design[tag]={'idx':0,'design':d['design']}
    f=Fluid(tag);m=reader(z,d)
    x,y,bits=dataset(f,d,'test')
    baseline=f.metric(x)
    assert len(x)==6000 and (f.metric(y)<baseline).all()
    pred=th.cat([m.run(a)for a in x.split(512)])
    gains=(f.metric(pred)>baseline)
    r=dict(P=rel(pred-y,y-x),counts=host(gains.sum(0)).tolist())
    if 'linear'in d['reference']:r['linear'],trmatch=fit_linear(f,d,x,y)
    else:trmatch=None
    terms=[2,3,7]
    out={j:[]for j in terms}
    for u in x.split(384):
        t=m.series(u,7)
        for j in terms:out[j].append(sum(t[:j],m.y0))
    for j in terms:
        a=th.cat(out[j])
        r['C'+str(j)]=rel(a-pred,pred-x)
        r['E'+str(j)]=rel(a-pred,pred-y)
        r['bad'+str(j)]=host(((f.metric(a)>baseline)!=gains).sum(0)).tolist()
    if key=='A10':
        c=draw(1531020001,2048)
        xx,yy=f.inputs(c),f.truth(c)
        r['small']=rel(m.run(xx)-yy,yy-xx)
    gaps={k:float(np.max(np.abs(np.asarray(r[k])-np.asarray(v))))for k,v in d['reference'].items()}
    return dict(run=key,tag=tag,kind=d['kind'],test_same=bits,train_same=trmatch,score=r,errors=gaps,
                stamp=stamp(),source=d['source_hash'],arrays=d['sha256'])
def report(p,out,seq):
    rec=[json.loads((p/(name+'.json')).read_text())for name in seq]
    assert len(rec)==46 and len(set(a['source']for a in rec))==46
    assert all(a['arrays']==seq[a['run']]['sha256'] for a in rec)
    group={};rows=[]
    for r in rec:
        obj=r['score'];row={k:r[k]for k in ('run','tag','kind')}
        row.update({k:obj.get(k)for k in ['P','linear','C2','C3','C7','E2','E3','E7','small']})
        for k in ('counts','bad2','bad3','bad7'):
            for j,key in enumerate('KZ'):row[key+'_'+k]=obj[k][j]
        rows.append(row)
    for t in ['S','G','W','T','VN03','XL2','A10']:
        rr=[a for a in rows if a['kind']==t];n=len(rr)
        means={k:float(np.mean([v[k]for v in rr]))for k in ['P','linear','C2','C3','C7','E2','E3','E7','small']if rr[0][k]!=None}
        if t=='T':means['corresponding_A']=float(np.mean([v['P']for v in rows if v['kind']=='S'and v['tag']!='S01']))
        group[t]=dict(n=n,average=means,max_abs=max(max(z['errors'].values())for z in rec if z['kind']==t),
                     max_C3=max(z['C3']for z in rr),max_E3=max(z['E3']for z in rr),
                     max_C7=max(z['C7']for z in rr),max_E7=max(z['E7']for z in rr),
                     test_bits=sum(sum(z['test_same'])for z in rec if z['kind']==t))
    assert max(v['max_abs']for v in group.values())<1e-8
    dest=Path(out);dest.mkdir(parents=True,exist_ok=True)
    record(dest/'earlier.json',group);table(dest/'earlier.csv',rows)
    for k,a in group.items():print(k,a['n'],a['average']['P'],a['average']['C3'],'max diff',a['max_abs'],flush=True)
if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser(description=__doc__)
    p.add_argument('archive');p.add_argument('root',type=Path);p.add_argument('ids',nargs='*')
    p.add_argument('--report',type=Path)
    args=p.parse_args();dest=args.root/'prior'
    seq=json.loads((home/'historical.json').read_text())
    with zipfile.ZipFile(args.archive)as z:
        assert z.read('historical.json')==(home/'historical.json').read_bytes()
        for name in args.ids or list(seq):
            start=time.perf_counter();fil=dest/(name+'.json')
            if fil.is_file():
                info=json.loads(fil.read_text());assert info['stamp']==stamp()
            else:
                info=score(z,name,seq[name]);save(dest,name,info)
            print(name,round(time.perf_counter()-start,2),info['test_same'],info['score']['P'],max(info['errors'].values()),flush=True)
            assert max(info['errors'].values())<1e-8,(name,info['errors'],info['score'])
            gc.collect()
    if args.report:report(dest,args.report,seq)
