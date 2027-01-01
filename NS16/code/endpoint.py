"""Score output interpolation against held-out velocities only after committing."""
from flows import *
from polar import frame,digest,interpolate
import time
def test(tag,k,dst,B,c,x,model):
    start=time.monotonic()
    info,p=interpolate(model.run,B,x)
    assert info['probes']==590721 and info['axes']==120 and info['leak']<1e-10
    save(dst,'commit',dict(info=info,tag=tag,model=k,module=sha(home/'polar.py'),
                  stamp=stamp(),rows=digest(x),parent=design[tag]['models'][k]['sha256']))
    # No target velocities or scores have been given to the interpolation algorithm.
    y=model.run(x);T0=Fluid(tag).truth(c)
    ref=json.loads((home/'access_reference.json').read_text())[tag][k]
    assert ref['record']['parent']==design[tag]['models'][k]['source_sha256']
    L,Q,M=model.series(x,3)
    u=p['affine'];v=u+p['quadratic'];w=v+p['repeated'];r=p['triple']
    def grade(yhat):
        delta=yhat-y
        rev=y[2048:]+y[:256]
        return dict(C=rel(delta[:2048],y[:2048]-x[:2048]),E=rel(delta[:2048],y[:2048]-T0),
                    reflection=rel(delta[2048:]+delta[:256],rev))
    scores={name:grade(q) for name,q in [('affine',u),('quadratic',v),('repeat',w),
        ('cubic',w+r),('reverse',w-r),('analytic',model.y0+L+Q+M)]}
    controls=dict(second=rel(p['quadratic']-Q,Q),third=rel(p['repeated']+r-M,M),share=rel(r,M))
    archive=ref['reference']['values']
    drift={key:{h:abs(v[h]-archive[key][h])for h in ('C','E')}for key,v in scores.items()}
    out=dict(scores=scores,controls=controls,archive_abs_difference=drift,commit=sha(dst/'commit.json'),
        same_frame=ref['record']['frame']==info['frame'],reference=sha(home/'access_reference.json'))
    save(dst,'score',out)
    print(tag,k,round(time.monotonic()-start,2),scores['cubic'],drift['cubic'],controls,flush=True)
if __name__=='__main__':
    for tag in sys.argv[2:] or list(design):
        f=Fluid(tag);B=frame(f.inputs(draw(f.desc['seed']['train'],28000)))
        c=draw(1531020001+f.idx*1000,2048)
        rows=f.inputs(c);x=th.cat([rows,-rows[:256]])
        for k in design[tag]['models']:
            dst=Path(sys.argv[1])/'endpoint'/(tag+'_'+k)
            test(tag,k,dst,B,c,x,Map(tag,k))
