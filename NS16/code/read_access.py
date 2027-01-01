"""Derive tables 24–27 from endpoint predictions, linked archive entries and decision bits."""
from pathlib import Path
import sys,json,hashlib,math
import numpy as np
code=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def checkmark(r,name):
    for a,k in [('flows.py','kernel'),('design.json','design'),(name+'.py','driver')]:
        assert sha(code/a)==r[k],(a,name)
def report(r,out):
    names=['N1L6','N1LE','N1LC','N1GCP']
    p=code/'precedents'
    reco=read(code/'access_reference.json')
    design=read(code/'design.json')
    older=read(p/'index.json')
    assert list(older)==['S02','S03','S04']
    findings={}
    for t,D in older.items():
        H=read(r/'history'/(t+'.json'))
        checkmark(H['stamp'],'precedents')
        assert H['source']==sha(p/'index.json')and sha(p/D['bits'])==D['sha']
        ids=['A6','IC','N1L6','N1LE'];assert H['model_ids']==ids and len(H['blocks'])==32
        with np.load(p/D['bits'],allow_pickle=False)as f:bits=f['bits']
        assert bits.shape==(32,4,2048,2)
        x=np.unpackbits(bits,axis=2).astype(bool)
        for i,b in enumerate(H['blocks']):
            assert b['seed']==1447711000+int(t[1:])*100+i
            assert b['sha']==hashlib.sha256(bits[i].tobytes()).hexdigest()
            assert b['counts']==x[i].sum(1).tolist()and max(b['worst_ref'])<0
            assert b['union']==x[i].any((0,2)).sum()
        counts=x.sum((0,2)).tolist()
        for i,k in enumerate(ids):
            a=D['models'][k]
            assert a['counts']==counts[i]
            for part in ['P','Pv']:assert abs(a[part]-H['scores'][k][part])<1e-9
            if i<2:
                ele=D['earlier'][k]
                assert ele['sha256']==sha(p/ele['file'])
            else:assert a['parent']==design[t]['models'][k]['source_sha256']
        assert counts[0][0]>counts[1][0] and counts[2][0]<counts[3][0]
        entry=findings[t]=dict(flow=D['flow'],tap=D['sensor'],earlier=D['models'],
            counts=counts,history_reference_union=sum(b['union']for b in H['blocks']),endpoint={})
        for k in names:
            folder=r/'endpoint'/(t+'_'+k)
            a=read(folder/'commit.json');s=read(folder/'score.json')
            ref=reco[t][k]; u=a['info']
            assert a['tag']==t and a['model']==k and a['module']==sha(code/'polar.py')
            assert s['commit']==sha(folder/'commit.json')and s['reference']==sha(code/'access_reference.json')
            assert a['parent']==design[t]['models'][k]['sha256']
            assert u['probes']==590721 and u['axes']==120 and u['leak']<1e-10
            checkmark(a['stamp'],'endpoint')
            assert set(u['predictions'])=={'affine','quadratic','repeated','triple'}
            z=s['scores']
            assert z['cubic']['C']<.001 and z['cubic']['E']<.02
            assert z['reverse']['C']>z['quadratic']['C']>z['cubic']['C']
            assert D['sensor'][k]['parent']==ref['record']['parent']==design[t]['models'][k]['source_sha256']
            dad=ref['reference']['values']['cubic']
            for q in ['C','E']:
                assert abs(z['cubic'][q]-dad[q])==s['archive_abs_difference']['cubic'][q]<.01*dad[q]
            entry['endpoint'][k]=dict(scores=z,terms=s['controls'],diff=s['archive_abs_difference']['cubic'],
                same_frame=s['same_frame'],original=dad)
        for k,data in entry['flow'].items():
            a=data['estimate']
            assert math.isclose(a['nu'],-a['beta']/abs(a['advection']),rel_tol=1e-8)
        print(t,'signed union',entry['history_reference_union'],'four endpoint comparisons verified')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'access.json').open('x',encoding='utf8')as w:json.dump(findings,w,ensure_ascii=False,allow_nan=False,indent=1)
if __name__=='__main__':report(Path(sys.argv[1]),Path(sys.argv[2]))
