"""Audit archived finite weight changes without re-solving for any witness.
python surgery.py path/to/NS16_rotations.zip RESULT_FOLDER [S02 ...]
The archive contains actual matrices and intended targets. Never extract it into a Python path.
"""
from flows import *
import copy,io,zipfile,time
def norm(a):return float(a.norm())
def unpack(z,name,sha):
    b=z.read(name)
    assert hashlib.sha256(b).hexdigest()==sha
    return np.load(io.BytesIO(b),allow_pickle=False)
def fc(z,tag,rec):
    m=Map(tag,'N1LE')
    with unpack(z,tag+'_N3FC.npz',rec['sha256'])as h:
        m.s=float(h['unit'])
        m.W=[T(h['w'+str(j)]).double() for j in range(5)]
        m.b=[T(h['b'+str(j)]).double() for j in range(5)]
    m.origin()
    return m
def copy_with_rotations(m,B,O):
    r=copy.copy(m);r.W=list(m.W)
    unit=th.eye(271,device=dev)
    for i,(w,axes,o)in enumerate(zip(m.W[1:4],B,O),1):
        r.W[i]=w+(w@axes)@(o-unit)@axes.T
    r.origin()
    return r
def coeffs(m,f):
    a,b=th.triu_indices(120,120,device=dev)
    scale=th.sqrt(1.+(a!=b).double())[:,None]
    J=f.V/m.s;Q=None
    pre=[];sources=[]
    for j in range(4):
        w=m.W[j];U=J@w
        pre.append(U)
        J=U*m.a[j][1]
        H=U[a]*U[b]*scale*m.a[j][2]
        Q=H if Q is None else H+(Q@w)*m.a[j][1]
    R=(m.W[4]*m.s)@f.V.T
    for j in range(3,-1,-1):
        U=pre[j]
        H=(U[a]*U[b]*scale*m.a[j][2])@R
        sources.append(H)
        R=m.W[j]@(m.a[j][1][:,None]*R)
    q=Q@(m.W[4]*m.s)
    assert rel(sum(sources)-q@f.V.T,q)<1e-8
    return dict(L=pre,sources=sources,Q=q,J=J@(m.W[4]*m.s))
def sv(m):
    return [np.linalg.svd(host(w),compute_uv=False)for w in m.W[1:4]]
def cert(m,r,f,src,svals,O):
    unit=th.eye(271,device=dev)
    spec=sv(r)
    new=coeffs(r,f)
    dif=new['Q']-src['Q']
    def matrix(w):return w@w.T
    return dict(sv=max(float(np.linalg.norm(a-b)/np.linalg.norm(a))for a,b in zip(svals,spec)),
         gram=max(rel(matrix(u)-matrix(v),matrix(u))for u,v in zip(m.W[1:4],r.W[1:4])),
         orth=max(rel(o.T@o-unit,unit)for o in O),
         const=max(norm(u-v)for u,v in zip(m.q,r.q)),full0=norm(m.y0-r.y0),
         lin=max(rel(u-v,u)for u,v in zip(src['L'],new['L'])),
         source=max(rel(u-v,u)for u,v in zip(src['sources'],new['sources'])),
         full1=rel(new['J']-src['J'],src['J']),full2=rel(dif,src['Q']),
         project2=rel(dif@f.V.T,src['Q']@f.V.T))
def get_sites(f,indices,mode,x):
    if mode in ('chain','abs'):return x[indices]
    # Rows of a historical prescreened bank are regenerated at the original block size.
    c=[]
    for i in indices:
        b,l=divmod(i,16384)
        c.append(draw(1635910000+1000*int(f.tag[1:])+b,16384)[l].copy())
    return f.inputs(np.stack(c))
def test(m,r,f,X,Y,parent,loss0,targets,base,margins,ex,info,word,c):
    z=th.cat([r.run(t)for t in X.split(2048)])
    loss=sq(z-Y)
    rels=loss/loss0-1.
    slices=(slice(0,28000),slice(28000,None))
    hi=[float(rels[s].abs().max())for s in slices]
    shift=[rel((z-parent)[s],(parent-Y)[s])for s in slices]
    eq=[float(loss[s].sum()/loss0[s].sum()-1) for s in slices]+[shift[0]/info['level']-1.]
    valid=(max(hi)<=1e-7 and max(abs(eq[0]),abs(eq[1]))<=1e-7 and abs(eq[2])<=1e-5 and
           max(c[k]for k in ['sv','gram','orth'])<=1e-10 and
           max(c[k]for k in ['lin','source','const','full0','full1','project2'])<=1e-7)
    strict_q=valid and c['full2']<=1e-7
    goals=np.array(info['targets'][word])
    actual=host(f.ratio(targets,r.run(targets)))
    hit=(goals*actual>0.).all(1)
    y=r.run(ex)
    moved=y-base
    a=sum(m.series(ex,3),m.y0);b=sum(r.series(ex,3),r.y0)
    I3=rel(b-a-moved,moved)
    oracle=info['reference'][word]
    success=bool(valid and hit.all())
    strict=bool(valid and (goals*actual).min()>1e-9)
    refs=[valid,strict_q,success,strict,int(hit.sum())]
    expected=[oracle[k]for k in ('valid','full2','success','strict','matched')]
    def gap(x,y):return float(np.max(abs(np.asarray(x)-np.asarray(y))))
    return dict(checks=c,hi=hi,eq=eq,shift=shift,valid=valid,full2=strict_q,success=success,strict=strict,
        matched=int(hit.sum()),signed=actual.tolist(),before=margins.tolist(),target=goals.tolist(),I3=I3,
        status_agrees=refs==expected,prior_status=expected,
        discrepancies=dict(hi=gap(hi,oracle['hi']),eq=gap(eq,oracle['eq']),shift=gap(shift,oracle['shift']),
                         actual=gap(actual,oracle['actual']),before=gap(margins,oracle['old']),
                         checks=max(abs(v-c[k])for k,v in oracle['checks'].items())))
def audit(z,w,tag,dest):
    f=Fluid(tag);d=f.desc
    def split(s):
        c=draw(d['seed'][s],d['split'][s]);return f.inputs(c),f.truth(c)
    a,b=split('train');c,e=split('val')
    X,Y=th.cat([a,c]),th.cat([b,e])
    for k in list(design[tag]['models'])+['N3FC']:
        name=tag+'_'+k;dossier=w['cohorts'][name]
        t=time.perf_counter()
        if k=='N3FC':
            m=fc(z,tag,w['fc'][tag])
            assert dossier['source']==w['fc'][tag]['source_sha256']
        else:
            m=Map(tag,k)
            assert dossier['source']==design[tag]['models'][k]['source_sha256']
        axes=T(unpack(z,name+'_axes.npy',dossier['axes']))
        src=coeffs(m,f);svals=sv(m)
        raw=th.cat([m.run(v)for v in X.split(2048)])
        diff=sq(raw-Y)
        for mode,desc in dossier['items'].items():
            out=Path(dest)/'surgery'/name
            file=out/(mode+'.json')
            digest=stamp()
            if file.exists():
                prev=json.loads(file.read_text());assert prev['stamp']==digest and prev['input']==desc['sha']
                continue
            sites=get_sites(f,desc['rows'],mode,X)
            before=host(f.ratio(sites,m.run(sites)))
            seed=1531020005+f.idx*1000 if mode in ('chain','abs') else 1635910501+1000*int(tag[1:])
            extra=f.inputs(draw(seed,192));ref=m.run(extra)
            rotations=T(unpack(z,name+'_'+mode+'.npy',desc['sha']))
            record=[]
            for i,O in enumerate(rotations):
                r=copy_with_rotations(m,axes,O)
                certificate=cert(m,r,f,src,svals,O)
                rec=test(m,r,f,X,Y,raw,diff,sites,ref,before,extra,desc,i,certificate)
                record.append(rec)
            save(out,mode,dict(stamp=digest,input=desc['sha'],tag=tag,parent=k,mode=mode,rows=desc['rows'],
                 level=desc['level'],records=record))
            print(name,mode,'success',sum(t['success']for t in record),'agree',sum(t['status_agrees']for t in record),
                  'max loss',max(max(t['hi']) for t in record),'Q',max(t['checks']['full2'] for t in record),
                  'sec',round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1])as z:
        w=json.loads(z.read('witnesses.json'))
        for tag in sys.argv[3:] or list(design):audit(z,w,tag,sys.argv[2])
    mismatches=[]
    for tag in sys.argv[3:] or list(design):
        for f in Path(sys.argv[2]).glob('surgery/'+tag+'_*/[a-z]*.json'):
            if not all(a['status_agrees']for a in json.loads(f.read_text())['records']):mismatches.append(str(f))
    if mismatches:raise ValueError(mismatches)
