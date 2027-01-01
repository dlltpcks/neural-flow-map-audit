"""Reproduce the five earlier fourth-layer inverse tests. GPU, one case per reader subprocess.
Usage: python invert.py NS16_inverse.zip RESULTS [--report NUMBERS]
Only the public probe array, parent, input scale and basis go to the historical reader.
Only after the reader exits do we load the hidden intervention arrays and score the results.
"""
import copy,zipfile,io,subprocess,tempfile,argparse
from flows import *
from finalcheck import table,record,digest
from training import draw as population
from signs256 import expand
def get(z,k,kind,expected):
    b=z.read(k+'_'+kind+'.npz')
    assert hashlib.sha256(b).hexdigest()==expected
    return b
def maps(parent,displacements):
    for d in displacements:
        m=copy.copy(parent)
        m.W=parent.W.copy()
        m.W[3]=m.W[3]+d
        m.origin()
        yield m
def one(z,k,ref,ds):
    w=home/'blind_change.py';assert sha(w)==ref['reader_hash']
    with tempfile.TemporaryDirectory()as path:
        temp=Path(path);source=temp/'public.npz'
        source.write_bytes(get(z,k,'public',ref['input_hash']))
        methods=ref['methods']
        specs=[r['spec']for r in methods.values()]
        assert all(v.split(':')[1] in ('C3','Y') for v in specs)
        subprocess.run([sys.executable,'-IB',str(w),str(source),str(temp),*specs],check=True,cwd=temp)
        sealed={};received={}
        for lab in methods:
            o=temp/(lab+'.npz')
            r=json.loads(o.with_suffix('.json').read_text())
            assert r['spec']==methods[lab]['spec'] and r['out']==sha(o) and r['input']==ref['input_hash']
            sealed[lab]=r['out']
            with np.load(o,allow_pickle=False)as file:
                received[lab]=(T(file['Z']),T(file['estimated']))
        with np.load(source,allow_pickle=False)as m:
            parent=Map.__new__(Map)
            parent.s=float(m['U'])
            parent.W=[T(m['W'+str(i)]).T.contiguous().double() for i in range(5)]
            parent.b=[T(m['b'+str(i)]).double() for i in range(5)]
            parent.origin()
            observed={s:T(m[s]) for s in ('X','V','Y','C3')}
    tag=ref['tag']
    prior=json.loads((home/'historical.json').read_text())
    d=prior['old'+tag]['design']
    design[tag]=dict(design=d,idx=0)
    f=Fluid(tag)
    with np.load(io.BytesIO(get(z,k,'axes',ref['axes_hash'])),allow_pickle=False)as m:
        Z=T(m['Z']);V=T(m['V'])
    assert rel(observed['V']-V,V)<1.e-12
    with np.load(io.BytesIO(get(z,k,'edits',ref['edit_hash'])),allow_pickle=False)as m:
        site=m['rows'];a=T(m['K'])
    assert len(a)==4 and len(site)==1
    u=parent.W[3];i=th.eye(271,device=dev)
    actual=[]
    for t in a:
        _,rot=expand(u,Z,t)
        actual.append(u@Z@(rot-i)@Z.T)
    train=f.inputs(population(d['pop'],d['seed']['train'],d['split']['train'])[site])
    def fields(n,off):
        coeff=population(d['pop'],ref['seed']+off,n)
        return th.cat([f.inputs(q)for q in np.array_split(coeff,math.ceil(n/640))])
    cal=fields(1536,0)
    X=fields(1024,1)
    assert digest(host(X))==ref['fields'] and rel(cal-observed['X'],cal)<1.e-12
    base=parent.run(X)
    delta=[];targets=[];qgap=ygap=0.
    for j,m in enumerate(maps(parent,actual)):
        delta.append(m.run(X)-base);targets.append(f.ratio(train,m.run(train)))
        q=th.cat([m.series(x,3)[2]for x in cal.split(256)])@V.T
        y=m.run(cal)@V.T
        qgap=max(qgap,rel(q-observed['C3'][j].double(),q))
        ygap=max(ygap,rel(y-observed['Y'][j].double(),y))
    assert max(qgap,ygap)<1.e-7
    data=[]
    for lab,(B,est) in received.items():
        candidates=u@B@est@B.T
        for j,m in enumerate(maps(parent,candidates)):
            effect=m.run(X)-base
            test=f.ratio(train,m.run(train))
            t=methods[lab]['errors'][j]
            qty=dict(weight=rel(candidates[j]-actual[j],actual[j]),change=rel(effect-delta[j],delta[j]),
                     projected=rel((effect-delta[j])@V.T,delta[j]@V.T))
            drift=max(abs(v-t[l])for l,v in qty.items())
            margin_diff=max(float((T(t['measured'])-targets[j]).abs().max()),float((T(t['predicted'])-test).abs().max()))
            same=int((test*targets[j]>0).all())
            assert drift<1.e-7 and margin_diff<1.e-8 and same==1,(k,j,lab,drift,margin_diff,same)
            data.append(dict(key=k,word=j,lab=lab,weight=qty['weight'],change=qty['change'],projection=qty['projected'],
                signs=same,drift=drift,margin_difference=margin_diff))
    print(k,max(q['drift']for q in data),qgap,ygap,flush=True)
    return dict(scores=data,payload=sealed,cubic_discrepancy=qgap,output_discrepancy=ygap,
        probe_hash=ref['input_hash'],holdout_hash=ref['fields'],stamp=stamp())
def summarize(folder,dest):
    refs=json.loads((home/'inverse_reference.json').read_text());rows=[];D={}
    for k in refs:
        y=json.loads((folder/(k+'.json')).read_text());assert len(y['scores'])==20
        assert y['probe_hash']==refs[k]['input_hash'] and y['holdout_hash']==refs[k]['fields']
        assert max(y['cubic_discrepancy'],y['output_discrepancy'])<1.e-7
        rows+=y['scores']
    for lab in ('c384','v384','c768','v768','free1024'):
        a=[q for q in rows if q['lab']==lab]
        assert len({(q['key'],q['word'])for q in a})==len(a)==20
        D[lab]=dict(hits=sum(q['signs']for q in a),**{k:max(q[k]for q in a)for k in ('weight','change','projection','drift','margin_difference')})
        assert D[lab]['drift']<1.e-7 and D[lab]['hits']==20
    dest.mkdir(exist_ok=True,parents=True);table(dest/'inverse.csv',rows);record(dest/'inverse.json',D)
    print(D)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive');p.add_argument('results',type=Path);p.add_argument('keys',nargs='*')
    p.add_argument('--report',type=Path);p.add_argument('--summary-only',action='store_true')
    a=p.parse_args()
    ref=home/'inverse_reference.json';context=json.loads(ref.read_text())
    path=a.results/'inverse'
    if not a.summary_only:
        with zipfile.ZipFile(a.archive)as z:
            assert z.read(ref.name)==ref.read_bytes()
            for k in a.keys or context:
                data=one(z,k,context[k],path)
                save(path,k,data)
    if a.report:summarize(path,a.report)
