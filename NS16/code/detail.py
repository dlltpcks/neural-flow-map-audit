"""Extra audits of lower baselines, precision and the worst decile. Same datasets and seeds as core.py."""
from compile_and_test import pack,utc
from other import features
from flows import *
import time,tempfile,subprocess
def physical(f,s):
    c=draw(f.desc['seed'][s],f.desc['split'][s])
    return f.inputs(c),f.truth(c)
def aff(x,y,v):
    b=x.mean(0);a=x-b
    d,P=th.linalg.eigh(a.T@a);sel=d>1.e-10*d[-1]
    W=P[:,sel]/d[sel].sqrt()
    return (v-b)@W@((a@W).T@(y-y.mean(0)))+y.mean(0)
def direct(m,x):
    def run(z):
        for w,b in zip(m.W[:-1],m.b[:-1]):
            z=nn.gelu(nn.linear(z,w.T.contiguous().float(),b.float()))
        return nn.linear(z,m.W[-1].T.contiguous().float(),m.b[-1].float())
    return th.cat([run(a)for a in (x/m.s).float().split(2048)])*m.s
def kernel(m,x,code,seed):
    # Near-rest form via the second derivative with three quadrature nodes.
    # Normalized P, pair and mix arrays are generated before seeing any target.
    h=pack(m,seed)
    p=h['perm'];g=np.random.default_rng(seed)
    for i in p:assert np.array_equal(i,g.permutation(512))
    for _ in range(2):b=(1.+g.random((4,512))*.25)*g.choice([-1.,1.],(4,512))
    h['amp']=b
    h['q']=np.stack([host(a)[perm] for a,perm in zip(m.q,p)])
    h['L0']=h['L']-np.eye(512)
    a,w=np.polynomial.legendre.leggauss(3);nodes=(1+a)/2
    h['nodes']=np.stack((nodes,w*(1.-nodes)/2.),1)
    d={k:T(v).float() for k,v in h.items()}
    def block(x):
        R=x@d['L0']+d['offset'];L=x@d['P'];q=[];total=th.zeros_like(x)
        for j in range(4):
            sl=slice(512*j,512*(j+1))
            u=L[:,sl]
            for i,o in enumerate(q):u=u+o@d['pair%d%d'%(i,j)]
            v=u/d['amp'][j];e=th.zeros_like(v)
            for s,w in d['nodes'].tolist():
                r=(d['q'][j]+s*v).square()
                e+=w*(2-r)*th.exp(-.5*r)
            e=(1./math.sqrt(2*math.pi))*e*v.square()*d['units'][j]
            total+=e@d['mix'][sl];q.append(e)
        return x+(R+total)
    return th.cat([block(a)for a in x.float().split(768)])
def leverage(v):
    v=v[:4096];v=v-v.mean(0);A=v.T@v;s=th.linalg.eigvalsh(A)
    return float((s/(s+1e-8*A.diagonal().mean())).sum())
def score(f,k,m,x,y,offset,out):
    ref=json.loads((home/'tail_reference.json').read_text())[f.tag+'_'+k]
    with tempfile.TemporaryDirectory(prefix='ns16_decile_')as t:
        p=Path(t)
        np.savez(p/'c.npz',**pack(m,offset+3));np.save(p/'x.npy',host(x))
        env=dict(PATH=os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        subprocess.run([sys.executable,'-IB',str(home/'standalone.py'),'c.npz','x.npy','z.npz'],cwd=t,env=env,check=True)
        save(out,'lock_'+k,dict(hash=sha(p/'z.npz'),time=utc(),evaluator=sha(home/'standalone.py')))
        with np.load(p/'z.npz',allow_pickle=False)as d:q={name:T(d[name]) for name in ('y3','y7')}
    z=m.run(x);ids=sq(z-y).argsort(descending=True,stable=True)[:205]
    flag=f.ratio(x,z)>0
    tab={}
    for j,v in q.items():
        signs=f.ratio(x,v)>0
        fp=host((signs&~flag).sum(0)).tolist();fn=host((~signs&flag).sum(0)).tolist()
        calc=rel((v-z)[ids],(z-y)[ids])
        tab[j]=dict(positive=host(flag.sum(0)).tolist(),FP=fp,FN=fn,E90=calc,latest=abs(calc-ref[j]['highE']),
                    match=fp==ref[j]['flags']['FP']and fn==ref[j]['flags']['FN'])
    return tab
def case(tag,folder):
    f=Fluid(tag);offset=1531020000+1000*f.idx
    x,y=physical(f,'train');v,w=physical(f,'test')
    a=aff(x,y,v)
    linear=rel(a-w,w-v)
    del x,y,a
    refs=json.loads((home/'detail_reference.json').read_text())
    c=draw(offset+1,2048);X=f.inputs(c);Y=f.truth(c)
    H=f.inputs(draw(offset,4096))
    out=Path(folder)/'detail'/tag
    ans={}
    for k in design[tag]['models']:
        m=Map(tag,k);base=m.run(v)
        r=refs[tag+'_'+k]
        result={}
        for code,z in [('held32',direct(m,v)),('kernel0',kernel(m,v,'kernel0',offset+3))]:
            q=z.double()
            result[code]=dict(P=rel(q-w,w-v),E=rel(q-base,base-w),mismatch=host(((f.ratio(v,q)>0)!=(f.ratio(v,base)>0)).sum(0)).tolist())
        drift={key:{h:abs(result[key][h]-r['prec'][key][h])for h in ('P','E')}for key in result}
        lev=[leverage(z)for z in features(m.W,m.b,m.s,H)]
        dec=score(f,k,m,X,Y,offset,out)
        ans[k]=dict(precision=result,drifts=drift,decile=dec,affine=linear,affine_diff=abs(linear-r['linear']),leverage=lev,
            lev_diff=max(abs(x-y['trained']['leverage'])for x,y in zip(lev,r['probe'])))
        print(tag,k,'affine',linear,'precision',result,'delta',drift,'tail',dec['y3']['E90'],dec['y7']['E90'],flush=True)
        save(out,k,ans[k])
    save(out,'report',dict(records=ans,stamp=stamp()))
if __name__=='__main__':
    th.backends.cudnn.allow_tf32=False
    for tag in sys.argv[2:]or list(design):case(tag,sys.argv[1])
