"""Evaluate every combination of removing individual local cubic emissions.
No optimization. Share forward prefixes only. Retain layer order and original operating points.
"""
from flows import *
from time import monotonic
def bits(x):
    return hashlib.sha256(np.packbits(x,axis=0).tobytes()).hexdigest()
def variants(m,x):
    result={}
    def node(i,key,h):
        if i==4:
            result[key]=(h@m.W[-1]+m.b[-1])*m.s
            return
        v=h@m.W[i]+m.b[i]
        y=nn.gelu(v)
        node(i+1,key,y)
        z=v-m.q[i]
        # Drop the cubic in this unit only. Descendants get the modified signal.
        node(i+1,key+(1<<i),y-m.a[i][3]*z*z*z)
    node(0,0,x/m.s)
    assert set(result)==set(range(16))
    return result
def negative_emissions(m,x):
    out={};v=x/m.s
    for i in range(4):
        h=v@m.W[i];v=h*m.a[i][1]
        term=-m.a[i][3]*h.pow(3)
        for j in range(i+1,4):term=(term@m.W[j])*m.a[j][1]
        out[1<<i]=term@(m.W[-1]*m.s)
    return out
def aggregate(m,x,f,sx):
    predicted=negative_emissions(m,x)
    check,dummy=m.local(x);del dummy
    e=rel(check+sum(predicted.values()),check)
    yy=variants(m,x)
    inc0=f.metric(yy[0])>sx
    singles={k:yy[k]-yy[0] for k in predicted}
    stats=[None]*16;flags=[]
    values=[];names=['pred','shift','err','add','dot']
    for mask in range(16):
        sel=[k for k in predicted if k&mask]
        if mask:
            actual=yy[mask]-yy[0]
            guess=sum(predicted[k]for k in sel)
            added=sum(singles[k]for k in sel)
            v=[u.square().sum()for u in (guess,actual,guess-actual,added-actual)]
            values.append(th.stack(v+[(guess*actual).sum()]))
            inc=f.metric(yy[mask])>sx
            proj=f.metric(yy[0]+guess)>sx
        else:
            inc=proj=inc0;values.append(x.new_zeros(len(names)))
        flags.extend([inc,proj])
    norms=host(th.stack(values));a=host(th.stack(flags))
    assert np.isfinite(norms).all()
    def sums(u):return u.sum(0).tolist()
    for k in range(16):
        inc,proj=a[2*k:2*k+2]
        stats[k]=dict(mask=k,counts=sums(inc),predicted=sums(proj),digest=bits(inc),forecast=bits(proj),
            fp=sums(~inc&proj),fn=sums(inc&~proj),new=sums(inc&~a[0]),gone=sums(a[0]&~inc),
            squares=dict(zip(names,norms[k].tolist())))
    return dict(decomposition_error=e,masks=stats)
def test(out,tag):
    prev=json.loads((out/'margins'/(tag+'.json')).read_text())['blocks']
    f=Fluid(tag);models={'A':Map(tag,'N1L6'),'J':Map(tag,'N1LE')};start=monotonic()
    blocks=[]
    for b in range(64):
        seed=4876100000+1000*int(tag[1:])+b
        c=draw(seed,8192);dg=hashlib.sha256(c.tobytes()).hexdigest()
        assert dg==prev[b]['sha_draw'] and seed==prev[b]['seed']
        x=f.inputs(c);sx=f.metric(x)
        results={fit:aggregate(m,x,f,sx)for fit,m in models.items()}
        for k,h in results.items():
            assert h['masks'][0]['digest']==prev[b]['choices'][k]['digest']
        blocks.append(dict(b=b,seed=seed,sha_draw=dg,results=results))
        if (b+1)%8==0 or b==0:print(tag,b+1,round(monotonic()-start,2),flush=True)
    save(out/'subsets',tag,dict(tag=tag,header=stamp(),plan=sha(home/'subsets_plan.md'),blocks=blocks))
if __name__=='__main__':
    for tag in design:test(Path(sys.argv[1]),tag)
