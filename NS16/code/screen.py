"""Rebuild the unlabelled near-boundary target lists without loading historical indices until scoring."""
from surgery import *
def screen(z,w,tag):
    f=Fluid(tag); keys=['N1L6','N1LE','N1GCP','N3FC']
    models={k:Map(tag,k) if k!='N3FC'else fc(z,tag,w['fc'][tag])for k in keys}
    models['N1LC']=Map(tag,'N1LC')
    selections={k:{}for k in models}
    x=f.inputs(draw(f.desc['seed']['train'],28000))
    for k,m in models.items():
        costs=sq(f.ratio(x,m.run(x)))
        inds=host(costs).argsort(kind='stable')[:4].tolist()
        selections[k].update(chain=inds,abs=inds)
    sts=[];t=time.time()
    for i in range(128):
        x=f.inputs(draw(1635910000+1000*int(tag[1:])+i,16384))
        costs=th.stack([sq(f.ratio(x,models[k].run(x)))for k in keys],dim=1)
        sts.append(host(costs))
        if i%16==15:print(tag,i+1,round(time.time()-t,1),flush=True)
    mat=np.concatenate(sts)
    choice=mat.sum(1).argsort(kind='stable')[:4].tolist()
    for i,k in enumerate(keys):
        a=mat[:,i]
        selections[k].update(near=a[:28000].argsort(kind='stable')[:4].tolist(),
                             far=a.argsort(kind='stable')[:4].tolist(),common=choice)
    checks={k:{q:(vals==w['cohorts'][tag+'_'+k]['items'][q]['rows'])for q,vals in m.items()}for k,m in selections.items()}
    return dict(sites=selections,checks=checks,stamp=stamp(),n=sum(sum(v.values())for v in checks.values()))
if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1])as z:
        w=json.loads(z.read('witnesses.json'))
        for tag in sys.argv[3:] or list(design):
            rec=screen(z,w,tag)
            save(Path(sys.argv[2])/'screen',tag,rec)
            print(tag,'matches',rec['n'],flush=True)
            assert rec['n']==22
