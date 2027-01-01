"""Test the output-space split and head swap from J to its 64-step continuation.
Requires surgery.py output, no change to saved weights.
"""
from surgery import *
from finalcheck import record,table,labels
def coeff(m,V):
    i,j=th.triu_indices(120,120,device=dev)
    weight=(1.+(i!=j).double()).sqrt()[:,None]
    L=V/m.s;H=None
    for w,a in zip(m.W[:4],m.a):
        u=L@w
        z=u[i]*u[j]*weight*a[2]
        H=z if H is None else z+(H@w)*a[1]
        L=u*a[1]
    return H
def swap(m,r,f):
    assert m.s==r.s
    c=draw(f.desc['seed']['test'],6000)
    x,y=f.inputs(c),f.truth(c)
    panel=[]
    for first in (m,r):
        for last in (m,r):
            z=copy.copy(first);z.W=first.W[:4]+last.W[4:];z.b=first.b[:4]+last.b[4:]
            z.origin()
            panel.append(th.cat([z.run(t)for t in x.split(1024)]))
    def flatten(m,low,hi):
        return th.cat([u.flatten() for i in range(low,hi) for u in (m.W[i],m.b[i])])
    def shift(i,j):
        a=flatten(m,i,j)
        return rel(flatten(r,i,j)-a,a)
    def outside(a):
        return rel(a.W[-1]-(a.W[-1]@f.V.T)@f.V,a.W[-1])
    return dict(test=[rel(a-y,y-x)for a in panel],
        hidden=shift(0,4),head=shift(4,5),before=outside(m),after=outside(r),
        residual_readout=rel(panel[-1]-panel[1],panel[-1]-panel[0]))
def one(folder,ref,z,w,tag):
    f=Fluid(tag);m=Map(tag,'N1LE');r=fc(z,tag,w['fc'][tag])
    row=swap(m,r,f);hist=ref[tag]
    cross=hist['crossed'];motion=hist['motion']
    gaps=[np.max(abs(np.array(row['test'])-cross['test'])),abs(row['residual_readout']-cross['residual_readout']),
          abs(row['hidden']-motion['first']['relative']),abs(row['head']-motion['last']['relative'])]
    delta=max(gaps)
    print('swap',tag,row,'max_gap',delta,flush=True)
    assert delta<1.e-8
    records=[];narch=0
    for k in labels:
        name=tag+'_'+k
        parent=r if k=='N3FC'else Map(tag,k)
        B=parent.W[4]*parent.s
        H=coeff(parent,f.V);Q=H@B;inside=B@f.V.T;outside=B-inside@f.V
        spec=float(np.linalg.norm(host(outside),ord=2));total=float(Q.norm())
        desc=w['cohorts'][name]
        Z=T(unpack(z,name+'_axes.npy',desc['axes']))
        for arm,info in desc['items'].items():
            path=folder/'surgery'/name/(arm+'.json')
            prev=json.loads(path.read_text())
            O=T(unpack(z,name+'_'+arm+'.npy',info['sha']))
            for i,v in enumerate(O):
                edited=copy_with_rotations(parent,Z,v)
                D=coeff(edited,f.V)-H
                p=float((D@inside).norm())/total
                q=float((D@outside).norm())/total
                actual=float((D@B).norm())/total
                hi=math.hypot(p,norm(D)*spec/total)
                assert hi+1.e-12>=actual
                assert abs(math.hypot(p,q)-actual)<1.e-12
                assert abs(actual-prev['records'][i]['checks']['full2'])<1.e-10
                if arm in ('chain','abs'):
                    historical=hist['tables'][k+'_'+arm]['values'][i]
                    errs=[abs(u-historical[t])for t,u in [('inside',p),('outside',q),('original',actual),('maxfull',hi)]]
                    narch+=1;delta=max(delta,max(errs));assert max(errs)<1.e-9 and (hi<=1.e-7)==historical['sufficient']
                records.append(dict(tag=tag,fit=labels[k],arm=arm,word=i,Q=actual,Qon=p,Qoff=q,bound=hi,
                        within=int(actual<=1.e-7),bound_sufficient=int(hi<=1.e-7),head_outside=rel(outside,B)))
        print(tag,k,'total',len(records),'max_gap',delta,flush=True)
    assert len(records)==88 and narch==40
    return dict(records=records,swap=row,rechecked=narch,max_gap=delta,stamp=stamp())
if __name__=='__main__':
    zpath=Path(sys.argv[1]);folder=Path(sys.argv[2]);refs=json.loads((home/'finish_reference.json').read_text())
    with zipfile.ZipFile(zpath)as z:
        w=json.loads(z.read('witnesses.json'));v={}
        for t in design:
            v[t]=one(folder,refs,z,w,t)
            save(folder/'heads',t,v[t])
        rows=[q for a in v.values()for q in a['records']]
        table(folder/'heads'/'heads.csv',rows)
        print(len(rows),'checks',sum(d['rechecked']for d in v.values()),'pass',sum(a['within']for a in rows),
              'sufficient',sum(a['bound_sufficient']for a in rows),flush=True)
