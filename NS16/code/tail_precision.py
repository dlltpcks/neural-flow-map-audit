"""Verify the accuracy floor for the little odd displacement. Post hoc numerical check.
Recreate identical forecasts first. Keep the inputs fixed and promote the stored coefficients and
parameters for a separate evaluation of the two nonlinear networks. Requires extended NumPy types.
"""
from flows import *
from compile_and_test import pack
from orders import edit,second,alt
from extended import Q,activate,pi,factors
import subprocess,os,tempfile,time
def high_order(d,X):
    with np.load(home/d['file'],allow_pickle=False)as z:
        scale=Q(z['unit'])
        W=[np.asfortranarray(z['w'+str(i)],dtype=Q)for i in range(5)]
        b=[z['b'+str(i)].astype(Q)for i in range(5)]
    shifts=[];top=Q(0.)
    for x in np.array_split(X,16):
        h=np.zeros(512,dtype=Q);v=x.astype(Q)/scale;w=v
        for i in range(4):
            q=h@W[i]+b[i];h=activate(q)
            u=v@W[i]+b[i];v=activate(u)
            a=w@W[i]+b[i];z=a-q
            top=max(top,*[np.max(np.abs(f))for f in (q,u,a,q-z)])
            # Phi(q) explicitly as a series, valid also at zero.
            phi=np.exp(-q*q/2)/np.sqrt(2*pi)
            cdf=Q(.5)+q*np.polynomial.polynomial.polyval(-q*q/2,factors)/np.sqrt(2*pi)
            slope=cdf+q*phi
            c3=phi*q*(q*q-4)/6
            w=(activate(a)+activate(q-z))/2+slope*z+c3*z*z*z
        # Remove the common intercept and do the last projection on the displacement.
        shifts.append(((w-v)@W[4])*scale)
    return np.concatenate(shifts),float(top)
def ratio(a,b):return float(np.sqrt(np.sum(a*a)/np.sum(b*b)))
def run(path,out):
    assert dev=='cpu'and np.finfo(Q).nmant>=63
    start=time.monotonic()
    for tag in design:
        for name in 'AJ':
            key=tag+'_'+name;md=path/'tail_test'/key/'commit.json'
            meta=json.loads(md.read_text())
            seed=meta['seed'];fit=alt.names[name]
            d=design[tag]['models'][fit];model=Map(tag,fit);f=Fluid(tag)
            c=draw(seed,8192)
            assert hashlib.sha256(c.tobytes()).hexdigest()==meta['source']
            x=f.inputs(c[:2048])
            with tempfile.TemporaryDirectory()as td:
                temp=Path(td)
                np.savez(temp/'compiled.npz',**pack(model,seed+9))
                np.save(temp/'x.npy',host(x),allow_pickle=False)
                env=dict(PATH=os.environ['PATH'],OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
                subprocess.run([sys.executable,'-IB',str(home/'tailworker.py')],cwd=temp,check=True,env=env)
                files={n:sha(temp/n)for n in ('x.npy','compiled.npz','shift.npy')}
                same={n:files[n]==meta['files'][n]for n in files}
                pred=np.load(temp/'shift.npy',allow_pickle=False)[1].astype(Q)
            g,peak=high_order(d,host(x))
            a=host(edit(model,x,'T')-model.run(x)).astype(Q)
            m=alt.loadweights(d)
            b=host(second(m,x,'T')-alt.predict(x,m,1)).astype(Q)
            assert np.isfinite(g).all() and np.any(g)
            base=dict(identity=same,files=files,commit=sha(md),stamp=stamp(),precision=sha(home/'extended.py'),
                bits=int(np.finfo(Q).nmant)+1,peak=peak,n=len(g),I=[ratio(y-g,g)for y in pred],
                drift=[ratio(y-g,g)for y in [a,b]],norm=float(np.sqrt(np.sum(g*g))))
            print(key,round(time.monotonic()-start,1),same,'I',base['I'],'drift',base['drift'],flush=True)
            save(out/'tail_precision',key,base)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
