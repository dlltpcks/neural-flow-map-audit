"""Illustrative fields. Select the first disagreement per direction per diagnostic in the first S02 blocks.
Re-evaluate the specific rows only. No search on the success of a component swap.
"""
import os
os.environ['NS_DEVICE']='cpu';os.environ['NS_THREADS']='1'
from flows import *
def main(out):
    f=Fluid('S02')
    models=[Map('S02',k)for k in ('N1L6','N1LE')]
    selected={}
    for b in range(64):
        seed=4876102000+b
        c=draw(seed,8192);x=f.inputs(c)
        raw=[m.run(x)for m in models]
        flag=[host(f.ratio(x,y)>0) for y in raw]
        for j,label in enumerate(['K','Z']):
            for r,name in enumerate(['A','J']):
                dest=label+'_'+name
                if dest in selected:continue
                ix=np.flatnonzero(flag[r][:,j]&~flag[1-r][:,j])
                if not len(ix):continue
                i=int(ix[0]);row=c[i:i+1];u=x[i:i+1]
                y=f.truth(row)
                def rate(a):return host(f.ratio(u,a)[0]*1e6).tolist()
                example=dict(tag=f.tag,seed=seed,block=b,row=i,solver=rate(y),draw=hashlib.sha256(c.tobytes()).hexdigest(),
                  waves=[[int(p),int(q),z.real,z.imag]for (p,q),z in zip(wave,row[0])if z!=0],choices={})
                for m,q,label2 in zip(models,models[::-1],('A','J')):
                    v=m.run(u);a=m.series(u);t=q.series(u)
                    T=sum(a[:2],m.y0)
                    loc=m.local(u)[0];H=a[2]-loc
                    D=q.local(u)[0];B=t[2]-D
                    e=v-y
                    margin=host(th.cat(((2*e*y).sum(1),sq(e)))*1e6/sq(u)).tolist()
                    ex=dict(error_to_step=rel(e,y-u),K_error_terms=margin)
                    for code,w in dict(parent=v,degree2=T,degree3=T+a[2],degree7=sum(a,m.y0),
                        add_local=T+loc,add_cross=T+H,swap_local=v+D-loc,swap_all3=v+t[2]-a[2],swap_cross=v+B-H,
                        remove=m.run(u,dose=0.),double=m.run(u,dose=2.),forecast0=v-loc,forecast2=v+loc).items():
                        ex[code]=rate(w)
                    assert abs(ex['parent'][0]-example['solver'][0]-sum(margin))<1e-7
                    assert ((ex['parent'][j]>0)==(name==label2))
                    example['choices'][label2]=ex
                selected[dest]=example
                print(dest,b,i,round(example['solver'][j],3),[[round(ex[h][j],3)for h in ['parent','degree2','degree3','degree7','remove','double','swap_all3']]for ex in example['choices'].values()])
        if len(selected)==4:break
    assert len(selected)==4
    save(out,'field_examples',selected)
if __name__=='__main__':main(sys.argv[1])
