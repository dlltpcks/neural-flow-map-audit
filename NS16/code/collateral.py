"""Audit collateral effects of all archived finite edits on the original held-out inputs.
Training losses are not protected on these rows. Check target sign prediction separately.
python collateral.py NS16_rotations.zip RESULT [S02 ...]
"""
from surgery import *
def raw(m,x):
    return th.cat([m.run(u)for u in x.split(2048)])
def poly(m,x):
    q=m.series(x,7)
    return {j:sum(q[:j],m.y0) for j in [2,3,7]}
def inspect(z,w,tag,folder):
    f=Fluid(tag)
    u=draw(f.desc['seed']['test'],6000);x=f.inputs(u);y=f.truth(u)
    train=f.inputs(draw(f.desc['seed']['train'],28000))
    for k in ('N1L6','N1LE','N1LC','N1GCP','N3FC'):
        name=tag+'_'+k;inf=w['cohorts'][name]
        B=T(unpack(z,name+'_axes.npy',inf['axes']))
        m=fc(z,tag,w['fc'][tag])if k=='N3FC'else Map(tag,k)
        base=raw(m,x);L=sq(base-y)
        raw_score=rel(base-y,y-x)
        out={};P=poly(m,x[:192])
        for mode,h in inf['items'].items():
            X=get_sites(f,h['rows'],mode,train)
            pre=m.run(X);pre_R=poly(m,X)
            O=T(unpack(z,name+'_'+mode+'.npy',h['sha']))
            arm=[]
            for i,o in enumerate(O):
                net=copy_with_rotations(m,B,o)
                yy=raw(net,x);err=sq(yy-y)
                deviation=err/L-1.
                post=net.run(X)
                directions=f.ratio(X,post)>0
                truth_there=host((T(h['targets'][i])*f.ratio(X,post))>0)
                R=poly(net,X)
                t=poly(net,x[:192])
                z0=dict(P=rel(yy-y,y-x),change=rel(yy-y,base-y)-1.,
                    held_mean=float(deviation.abs().mean()),held_max=float(deviation.abs().max()),
                    within=int((deviation.abs()<=1.e-7).sum()),moved=rel(yy-base,base-y),
                    joint=int(truth_there.all()),directions=host(directions).astype(int).tolist(),
                    I={},flips={},misread={},actual=host(f.ratio(X,post)).tolist())
                for j in [2,3,7]:
                    pred=pre+(R[j]-pre_R[j])
                    z0['flips'][j]=int(((f.ratio(X,pred)>0)!=directions).sum())
                    z0['misread'][j]=int(((f.ratio(X,R[j])>0)!=directions).sum())
                    z0['I'][j]=rel((t[j]-P[j])-(yy-base)[:192],(yy-base)[:192])
                arm.append(z0)
            out[mode]=arm
        save(folder/'collateral',name,dict(tag=tag,fit=k,original=raw_score,arms=out,stamp=stamp()))
        print(name,len(out),'max I7',max(q['I'][7]for b in out.values()for q in b),flush=True)
if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1])as z:
        w=json.loads(z.read('witnesses.json'))
        for tag in sys.argv[3:]or list(design):inspect(z,w,tag,Path(sys.argv[2]))
