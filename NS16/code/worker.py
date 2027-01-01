"""Binary pipe adapter for the independent NumPy evaluator. Only input rows and a coefficient file are supplied."""
import sys,os
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from standalone import compute
assert 'torch'not in sys.modules and 'flows'not in sys.modules and 'scipy'not in sys.modules
with np.load(sys.argv[1],allow_pickle=False)as p:A={k:p[k]for k in p.files}
n=8192;chunk=int(os.getenv('NS_CHUNK','128'))
while True:
    data=sys.stdin.buffer.read(n*512*8)
    if not data:break
    x=np.frombuffer(data,np.float64).reshape(n,512)
    buf=np.empty((3,n,512),np.float64)
    for j in range(0,n,chunk):
        ix=slice(j,j+chunk)
        h=compute(A,x[ix])
        buf[0,ix]=h['y3'];buf[1,ix]=h['y7'];buf[2,ix]=h['local']-h['y2']
    if not np.isfinite(buf).all():raise ArithmeticError
    assert 'torch'not in sys.modules and 'flows'not in sys.modules
    sys.stdout.buffer.write(memoryview(buf).cast('B'))
    sys.stdout.buffer.flush()
