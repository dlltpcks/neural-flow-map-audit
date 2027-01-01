"""Regenerate the FIRST S02 held-out example in the endpoint comparison.
Use observed velocity fields only after computing the interpolant.
"""
from flows import *
from polar import frame,interpolate
tag='S02'
f=Fluid(tag);B=frame(f.inputs(draw(f.desc['seed']['train'],28000)))
c=draw(1531020001+f.idx*1000,2048)
fields=f.inputs(c);x=th.cat([fields,-fields[:256]])
case=dict(tag=tag,panel='isolated',row=0,n=2048,spec={})
def grid(x):
    y=host(x)[np.argsort(host(f.cols))].reshape(16,16,2)
    return y.tolist()
for k in ('N1L6','N1LE'):
    folder=Path(sys.argv[1])/'endpoint'/(tag+'_'+k)
    m=Map(tag,k)
    details,p=interpolate(m.run,B,x)
    ref=json.loads((folder/'commit.json').read_text())
    q=json.loads((folder/'score.json').read_text())
    approx=p['affine']+p['quadratic']+p['repeated']+p['triple']
    same=details==ref['info']
    y=m.run(x);truth=f.truth(c)
    diff=rel(approx[:2048]-y[:2048],y[:2048]-truth)
    assert abs(diff-q['scores']['cubic']['E'])<1e-10
    first=rel(approx[0]-y[0],y[0]-truth[0])
    result=dict(original=grid(y[0]),interpolated=grid(approx[0]),quadratic=grid(p['affine'][0]+p['quadratic'][0]),
      E=first,same_forecast_hashes=same,block_E=diff)
    case['spec'][k]=result
    case.update(input=grid(x[0]),truth=grid(truth[0]))
    print(tag,k,'E',first,'block',diff,'same hashes',same,flush=True)
save(Path(sys.argv[2]),'example_outputs',case)
