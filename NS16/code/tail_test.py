"""Falsification and recovery of the small odd-tail shift by compiled polynomials."""
from flows import *
from compile_and_test import pack,utc
from orders import edit,second,alt
import os,tempfile,subprocess
def run(out,tag,k):
    assert dev=='cpu'
    fit=alt.names[k]
    seed=4876100000+1000*int(tag[1:])
    c=draw(seed,8192)
    f=Fluid(tag);x=f.inputs(c[:2048])
    m=Map(tag,fit);cfg=design[tag]['models'][fit]
    wd=alt.loadweights(cfg)
    script=home/'tailworker.py'
    dst=out/'tail_test'/(tag+'_'+k)
    with tempfile.TemporaryDirectory()as td:
        p=Path(td)
        np.savez(p/'compiled.npz',**pack(m,seed+9))
        np.save(p/'x.npy',host(x),allow_pickle=False)
        env=dict(PATH=os.environ['PATH'],OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
                 CUDA_VISIBLE_DEVICES='')
        subprocess.run([sys.executable,'-IB',str(script)],cwd=p,check=True,env=env)
        rec=dict(utc=utc(),source=hashlib.sha256(c.tobytes()).hexdigest(),name=k,tag=tag,seed=seed,fields=2048,
              weights=cfg['sha256'],files={fn:sha(p/fn)for fn in ('x.npy','compiled.npz','shift.npy')},
              plan=sha(home/'tail_plan.md'),code={f:sha(home/(f+'.py'))for f in
              ('orders','flows','margins','tail_test','tailworker','standalone','compile_and_test')})
        save(dst,'commit',rec)
        pred=T(np.load(p/'shift.npy',allow_pickle=False))
    begin=utc()
    yp=m.run(x);baseline=alt.predict(x,wd,1);scores={}
    for i,key in enumerate(('C','T','CT')):
        true=(m.run(x,dose=0.)if key=='CT'else edit(m,x,key))-yp
        check=(alt.predict(x,wd,0)if key=='CT'else second(wd,x,key))-baseline
        assert float(true.norm())>0
        scores[key]=dict(norm=float(true.norm()),drift=rel(true-check,true),
                    I=[rel(q-true,true)for q in pred[i]],I_alt=[rel(q-check,check)for q in pred[i]])
    save(dst,'scores',dict(reference_time=begin,environment=stamp(),commit=sha(dst/'commit.json'),data=scores))
    print(tag,k,[(t,[round(s,8)for s in u['I']],u['drift'])for t,u in scores.items()],flush=True)
if __name__=='__main__':
    for tag in design:
        for k in 'AJ':run(Path(sys.argv[1]),tag,k)
