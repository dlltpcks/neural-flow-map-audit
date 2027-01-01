"""Independent CPU calculation and post-commit scoring on ALL fresh fields.
Run after newpanel.py. The CPU scorer re-evaluates the nonlinear map and the gain edits. Its error
normalizer is the saved squared L2 error from the all-field GPU simulation for that block and fit.
The isolated calculator does not consume that file or run either of the two ground truth functions.
"""
import os
os.environ['NS_DEVICE']='cpu'
os.environ.setdefault('NS_THREADS','1')
from compile_and_test import *
import time,shutil
def fingerprint(r):return hashlib.sha256(memoryview(np.ascontiguousarray(r)).cast('B')).hexdigest()
def finite(k):
    return dict(kernel=sha(home/'flows.py'),worker=sha(home/'worker.py'),evaluator=sha(home/'standalone.py'),
                pack=sha(home/'compile_and_test.py'),driver=sha(Path(__file__)),design=sha(home/'design.json'),parent=k,
                torch=str(th.__version__),numpy=np.__version__,method='isolated numpy -> recorded digest -> nonlinear CPU scoring')
def count_metrics(f,m,x,q,k,a):
    n=len(x);base=f.metric(x)
    v=m.run(x)
    oraw=f.metric(v)>base
    assert host(oraw.sum(0)).tolist()==a['table'][k]['n']
    out=dict(norm=float(sq(v-x).sum()),err_ref=a['table'][k]['err'],actual=host(oraw.sum(0)).tolist(),
             actual_bits=fingerprint(np.packbits(host(oraw),axis=0)))
    def mismatch(pred,actual):
        y=f.metric(pred)>base
        return dict(fp=host((y&~actual).sum(0)).tolist(),fn=host((~y&actual).sum(0)).tolist())
    for i,d in enumerate(('cubic','seventh')):
        out[d]=dict(delta=float(sq(q[i]-v).sum()),**mismatch(q[i],oraw))
    if k!='N1LC':
        for r in (0,2):
            z=m.run(x,dose=r);changes=f.metric(z)>base
            assert host(changes.sum(0)).tolist()==a['table'][k+'_'+str(r)]['n']
            mvt=z-v;forecast=q[2]*(r-1.)
            out['r'+str(r)]=dict(delta=float(sq(forecast-mvt).sum()),motion=float(sq(mvt).sum()),
                              **mismatch(q[1]+forecast,changes))
    return out
def combine(records):
    a=dict(samples=8192*len(records),counts=np.sum([b['actual']for b in records],0).tolist())
    for k in ('cubic','seventh','r0','r2'):
        if k not in records[0]:continue
        cur=[z[k]for z in records];r={t:np.sum([q[t]for q in cur],0).tolist()for t in ('fp','fn')}
        e=sum(z['delta']for z in cur)
        if k.startswith('r'):r.update(I=math.sqrt(e/sum(z['motion']for z in cur)))
        else:r.update(C=math.sqrt(e/sum(z['norm']for z in records)),E=math.sqrt(e/sum(z['err_ref']for z in records)))
        a[k]=r
    return a
def audit_one(folder,tag,k):
    t=time.monotonic()
    root=folder/'stream'/(tag+'_'+k);root.mkdir(exist_ok=True,parents=True)
    f=Fluid(tag);m=Map(tag,k);st=finite(k)
    records=[]
    with tempfile.TemporaryDirectory(prefix='ns16_coeff_')as tmp:
        coef=Path(tmp)/'response.npz'
        np.savez(coef,**pack(m,1531020003+1000*f.idx))
        st['compiled']=sha(coef)
        cmd=[sys.executable,'-B','-I',str(home/'worker.py'),str(coef)]
        env=dict(PATH=os.environ['PATH'],OPENBLAS_NUM_THREADS=os.getenv('NS_BLAS','2'),OMP_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',NS_CHUNK=os.getenv('NS_CHUNK','128'))
        proc=subprocess.Popen(cmd,cwd=tmp,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        try:
            for i in range(64):
                if (folder/'stream/STOP').exists()or shutil.disk_usage(folder).free<1_130_000_000:raise RuntimeError('limit')
                if time.time()>float(os.getenv('NS_UNTIL','inf')):raise RuntimeError('deadline')
                src=folder/'replication'/tag/('b%02d.json'%i);a=json.loads(src.read_text())
                name='b%02d'%i;commit='lock%02d'%i;p=root/(name+'.json')
                if p.exists():
                    w=json.loads(p.read_text())
                    assert w['commit']==sha(root/(commit+'.json'))and w['identity']==st and w['ref']==sha(src)
                    records.append(w);continue
                assert a['seed']==4876100000+1000*int(tag[1:])+i
                c=draw(a['seed'],8192);assert fingerprint(c)==a['sha_draw']
                x=f.inputs(c)
                inp=host(x).copy(order='C')
                proc.stdin.write(memoryview(inp).cast('B'));proc.stdin.flush()
                y=proc.stdout.read(3*inp.nbytes)
                if len(y)!=3*inp.nbytes:raise RuntimeError(('stream',proc.poll(),len(y)))
                lock=dict(when=utc(),inputs=fingerprint(inp),response=hashlib.sha256(y).hexdigest(),compiled=st['compiled'])
                if not (root/(commit+'.json')).exists():save(root,commit,lock)
                else:
                    old=json.loads((root/(commit+'.json')).read_text())
                    assert all(old[t]==lock[t]for t in ('inputs','response','compiled'))
                # All neural evaluations for this block occur below this point.
                value=th.from_numpy(np.frombuffer(y,dtype=np.float64).reshape(3,len(x),512).copy());del y
                t1=utc();result=count_metrics(f,m,x,value,k,a)
                result.update(identity=st,ref=sha(src),commit=sha(root/(commit+'.json')),scoring=t1,block=i)
                save(root,name,result);records.append(result)
                del x,value,inp
                if not i or (i+1)%8==0:print(tag,k,i+1,'seconds',round(time.monotonic()-t,2),'summary',combine(records),flush=True)
            proc.stdin.close()
            if proc.wait()!=0:raise RuntimeError('worker exit')
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
    total=combine(records)
    if not (root/'total.json').exists():save(root,'total',total)
    assert json.loads((root/'total.json').read_text())==total
if __name__=='__main__':
    for t in sys.argv[2:]or list(design):
        for k in ('N1L6','N1LE','N1LC','N1GCP'):audit_one(Path(sys.argv[1]),t,k)
