"""Generate three specific S02 examples and two compiled coefficient files from checkpoints.
Run after inspect_fields.py. See try_example.py for the NumPy-only end-user demonstration.
"""
import os
os.environ['NS_DEVICE']='cpu';os.environ['NS_THREADS']='1'
from compile_and_test import *
def make(numbers,dest):
    dest.mkdir(parents=True,exist_ok=True)
    items=json.loads((numbers/'field_examples.json').read_text())
    cases=['K_A','Z_J','K_J']
    f=Fluid('S02')
    seed=4876102000
    ids=[items[k]['row']for k in cases]
    assert ids==[642,751,6367]and items['Z_A']['row']==items['K_J']['row']
    draws=draw(seed,8192)
    assert hashlib.sha256(draws.tobytes()).hexdigest()==items['K_J']['draw']
    sample=host(f.inputs(draws[ids]))
    with (dest/'X.npy').open('xb')as fd:np.save(fd,sample)
    with (dest/'basis.npz').open('xb')as fd:np.savez(fd,V=host(f.V),weights=host(f.w),indices=ids)
    for lab,k in [('A','N1L6'),('J','N1LE')]:
        m=Map('S02',k)
        with (dest/(lab+'.npz')).open('xb')as stream:np.savez(stream,**pack(m,1531020003+1000*f.idx))
    for target in sorted(dest.glob('*')):print(target.name,sha(target))
if __name__=='__main__':make(Path(sys.argv[1]),Path(sys.argv[2]))
