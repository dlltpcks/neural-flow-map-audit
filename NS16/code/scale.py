"""Replay every checkpoint in the scale controls. Run prior.py first.
Shares 21 A6 checkpoints with the earlier cohort. Each tag appears exactly five times.
"""
from prior import *
import argparse
def evaluate(z,src,key,d):
    path=src/'scale'/(key+'.json')
    if d['kind']=='A6':
        s=json.loads((src/'prior'/('old'+d['tag']+'.json')).read_text())
        assert s['source']==d['source_hash'] and s['arrays']==d['sha256']
        r=s['score']
        u=dict(s,run=key,kind='A6',stamp=stamp())
        u['errors']={k:float(np.max(np.abs(np.asarray(r[k])-np.asarray(v))))for k,v in d['reference'].items()}
    elif path.exists():
        u=json.loads(path.read_text());assert u['stamp']==stamp()
    else:u=score(z,key,d)
    gaps={}
    for k,v in d['reference'].items():
        actual=u['score'][k]
        dx=float(np.max(np.abs(np.asarray(v)-np.asarray(actual))))
        assert dx==u['errors'][k]
        # Normalize large values, especially where the order-seven extrapolation diverges.
        gaps[k]=dx/max(1.,float(np.max(np.abs(v))))
    u['scaled_gap']=gaps
    if not path.exists():save(path.parent,key,u)
    assert json.loads(path.read_text())==u
    print(key,'P',u['score']['P'],'C3',u['score']['C3'],'max normalized diff',max(gaps.values()),flush=True)
    assert all(gaps[k]==0 for k in ('bad2','bad3','bad7','counts')) and max(gaps.values())<1e-7,(key,gaps)
    return u
def summarize(src,index,dest):
    rows=[]
    for key,d in index.items():
        r=json.loads((src/'scale'/(key+'.json')).read_text())
        tag=d['tag'];s=r['score'];assert r['kind']==d['kind']
        ref=json.loads((src/'prior'/('old'+tag+'.json')).read_text())['score']
        assert d['source_hash']==r['source']
        row=dict(tag=tag,arm=d['kind'],**{j:s[j]for j in ('P','C2','E2','C3','E3','C7','E7')},affine=ref['linear'],
            better=int(s['P']<min(1.,ref['linear'])),high_difference=max(r['scaled_gap'].values()),P_gap=r['errors']['P'])
        for name in ['counts','bad2','bad3','bad7']:
            for j,k in enumerate('KZ'):row[name+'_'+k]=s[name][j]
        rows.append(row)
    assert len(set(y['tag']for y in rows))==21
    summary={}
    for f in ('A6','A1','J6','J1','R6'):
        v=[r for r in rows if r['arm']==f]
        assert len({r['tag']for r in v})==len(v)==21
        def each(k):return [r[k]for r in v]
        names=('P','C2','C3','C7','E2','E3','E7')
        data=dict(mean={k:float(np.mean(each(k)))for k in names},median={k:float(np.median(each(k)))for k in names},
                  better=sum(each('better')),C_pass=sum(q<=.1 for q in each('C3')),E_pass=sum(q<=.1 for q in each('E3')),
                  max_gap=max(each('high_difference')),Pgap=max(each('P_gap')))
        print(f,data['mean']['P'],data['mean']['C3'],data['better'],data['max_gap'])
        summary[f]=data
    record(dest/'scale.json',summary);table(dest/'scale.csv',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive');p.add_argument('root',type=Path);p.add_argument('ids',nargs='*')
    p.add_argument('--report',type=Path)
    args=p.parse_args();seq=json.loads((home/'scale_reference.json').read_text())
    with zipfile.ZipFile(args.archive)as z:
        assert z.read('scale_reference.json')==(home/'scale_reference.json').read_bytes()
        for key in args.ids or list(seq):evaluate(z,args.root,key,seq[key])
    if args.report:summarize(args.root,seq,args.report)
