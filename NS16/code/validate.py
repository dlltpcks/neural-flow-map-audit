"""Validate fresh outputs. Core, controls, new cases, and rotation witnesses are separate checks.
Run "python validate.py out" after the full frozen suite. Add --rotations or --training only if run.
"""
import json,sys,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def load(f):return json.loads(Path(f).read_text())
def hashfile(f):
    with open(f,'rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def diff(a,b):return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
def status(b,reason):
    if not b:raise ValueError(reason)
def tagkeys():
    for tag,t in load(root/'design.json').items():
        for k in t['models']:yield tag,k,tag+'_'+k
def core(folder,tags):
    ref=load(root/'archive.json');report=[]
    for tag in tags:
        r=load(folder/'core'/(tag+'.json'))
        key=['P','V','K','Z','C3','C7','E3','E7','I3','I7']
        gap={a:max(diff(z[a],ref[tag][k][a])for k,z in r['rows'].items()) for a in key}
        status(max(gap.values())<1e-9 and len(r['rows'])==4 and r['extra']['direct64']<1e-8,tag)
        report.append(dict(tag=tag,errors=gap,solver=r['extra']['direct64']))
    return report
def eventcheck(folder):
    oracle=load(root/'decisions.json')
    ref=load(root/'archive.json')
    n=0;status0={};drift=[];ledger={}
    for mode,bank in oracle.items():
        full=mode=='stress'
        assert len(bank)==(12 if full else 9)
        for name,digests in bank.items():
            tag,k=name.split('_');base=ref[tag][k]
            dst=folder/mode/name
            rows=[load(dst/('%03d.json'%j))for j in range(len(digests))]
            status(len(rows)==(128 if full else 32),'size '+name)
            same=[i for i,(u,v)in enumerate(zip(rows,digests))if u['sha']==v and u['case']==[mode,tag,k,i]]
            n+=len(same)
            status0[mode+'/'+name]=[len(same),len(rows)]
            total=load(dst/'total.json')
            for t in ['actual','pair','fp','fn','ref','union']:
                status(np.array_equal(total[t],np.sum([z[t]for z in rows],0)),name+' '+t)
            status(sum(total['ref'])==0,name+' simulation')
            if full:
                for i,q in enumerate(('KE','EN')):
                    for j,l in enumerate(('3','7')):
                        r=base['stress'][q+l]
                        status([r['events'],r['fp'],r['fn'],r['actual_pairs']]==
                          [total['actual'][0][i],total['fp'][j][i],total['fn'][j][i],total['pair'][0][i]],name+' '+q+l)
            else:
                pred=np.asarray(total['actual'][1:])+np.asarray(total['fp'])-np.asarray(total['fn'])
                status(total['actual']+pred.tolist()==base['dose'],name+' dose')
                drift.append(diff(total['I'],base['Iodd']))
            rec=ledger.setdefault(mode,{}).setdefault(k,[])
            rec.append(total)
    grouped={}
    for kind,sets in ledger.items():
        grouped[kind]={}
        for k,records in sets.items():
            combined={h:np.sum([r[h]for r in records],0).tolist()for h in ('actual','pair','fp','fn','rows','union')}
            if kind=='dose':combined['Imax']=max(max(t['I'])for t in records)
            grouped[kind][k]=combined
    return dict(compared=status0,blocks=n,max_odd_gap=max(drift),totals=grouped)
def remaining(folder,stage2=None):
    ret=dict(largest_polynomial=0,cuts=[],other_gap=0,passes=0,radial_gap=0,radial=0)
    for tag,k,name in tagkeys():
        path=folder/'polynomial'/name
        v=load(path/'score.json')
        assert v['commit']==hashfile(path/'commit.json')
        ret['largest_polynomial']=max(ret['largest_polynomial'],max(v['errors'].values()))
        ret['passes']+=sum(int(l[o]['passes'])for l in v['gate'].values()for o in ['3','7'])
        g=load((folder if stage2 is None else stage2)/'waves'/(tag+'.json'))['rows'][k]
        q=g['mask']
        ret['cuts'].append(dict(name=name,n=q['supported']['n'],main_gap=g['diff'],
             ctrl_raw=g['full_random_drift'],ctrl_supported=g['supported_random_drift'],
             discrepancies=sum(x['err_diff_count']for x in q['control_check']),
             discrepancies_with_pair=sum(x['err_diff_supported']for x in q['control_check'])))
        m=load(folder/'other'/(tag+'.json'))['models'][k]
        ret['other_gap']=max(ret['other_gap'],max(m['deltas'].values()))
        if k!='N1LC':
            v=load(folder/'radial'/(name+'.json'))
            ret['radial_gap']=max(ret['radial_gap'],v['delta'])
            ret['radial']+=int(v['equal'])
    return ret
def fresh(folder):
    totals=[];cells=[];n=0
    for tag in load(root/'design.json'):
        r=folder/'replication'/tag
        raw=[load(r/('b%02d.json'%b))for b in range(64)];agg=load(r/'total.json')
        assert len(set(z['sha_draw']for z in raw))==64
        assert [x['seed']for x in raw]==[4876100000+1000*int(tag[1:])+b for b in range(64)]
        assert all(max(x['sim_max'])<0 and x['n']==8192 for x in raw)
        assert len(raw)*8192==agg['N']
        for k,y in agg['table'].items():
            items=[j for j in raw if k in j['table']]
            y0=sum(j['table'][k]['err']for j in items);x0=sum(j['denom']for j in items)
            assert abs(y['P']-(y0/x0)**.5)<1e-12
            assert y['n']==np.sum([j['table'][k]['n']for j in items],0).tolist()
        n+=agg['N'];totals.append(agg['table']);cells.append(agg['cells']['N1LE'])
    out={}
    for k in totals[0]:
        out[k]=dict(n=np.sum([a[k]['n']for a in totals],0).tolist(),N=sum(a[k]['size']for a in totals),
              projectedK=sum(a[k]['projectedK']for a in totals),Pmean=float(np.mean([a[k]['P']for a in totals])),
              P_each=[a[k]['P']for a in totals])
    return dict(size=n,cells=np.sum(cells,0).tolist(),table=out)
def rotations(folder):
    q={};ledger=[]
    for path in sorted((folder/'surgery').glob('*/*.json')):
        obj=load(path)
        q.setdefault(obj['parent'],{}).setdefault(obj['mode'],[]).extend(obj['records'])
        ledger.extend(obj['records'])
    out={}
    for key,arms in q.items():
        out[key]={}
        for arm,r in arms.items():
            assert len(r)==12
            cell={k:sum(int(z[k]) for z in r) for k in ('valid','full2','success','strict','status_agrees')}
            cell['full_success']=sum(int(t['full2'] and t['success'])for t in r)
            cell['max_loss']=max(max(t['hi'])for t in r)
            cell['Q']=max(t['checks']['full2']for t in r)
            out[key][arm]=cell
    assert len(ledger)==264
    return dict(n=len(ledger),cells=out,agreements=sum(r['status_agrees']for r in ledger),
        max_loss=max(max(t['hi'])for t in ledger),I3_max=max(r['I3']for r in ledger),
        checks={k:max(r['checks'][k]for r in ledger)for k in ledger[0]['checks']},
        differences={k:max(r['discrepancies'][k]for r in ledger)for k in ledger[0]['discrepancies']})
def training(folder,tags):
    out={}
    for tag in tags:
        d=folder/'training';v=load(d/(tag+'_done.json'))
        c=[load(d/(tag+'_'+h+'.json'))for h in ['L6','IC','LI','LC']]
        out[tag]=dict(logged=sum(x['n']for x in c),equal=sum(x['identical']for x in c),
                 weights=sum(x['exact']for x in v['results'].values()),match=v['match'],data=all(v[j]['exact']for j in ['train','val','test']))
    return out
def audit(folder,stage2=None,rotate=True):
    d=load(root/'design.json');tags=list(d)
    for tag,k,n in tagkeys():
        h=d[tag]['models'][k]
        status(hashfile(root/h['file'])==h['sha256'],n)
    r=dict(core=core(folder,tags),events=eventcheck(folder),fresh=fresh(folder),controls=remaining(folder,stage2))
    if rotate:r['rotations']=rotations(folder)
    return r
def check(r):
    assert r['events']['blocks']==1824 and r['events']['max_odd_gap']<1e-9
    z=r['controls']
    assert z['passes']==96 and z['largest_polynomial']<1e-9 and z['other_gap']<1e-7
    assert z['radial']==9 and z['radial_gap']<1e-9
    assert max(max(v['main_gap'],v['ctrl_supported'])for v in z['cuts'])<1e-8
    if 'rotations'in r:assert r['rotations']['agreements']==264
if __name__=='__main__':
    d=Path(sys.argv[1]);t=list(load(root/'design.json'))
    if '--quick'in sys.argv:r=core(d,t[:1])
    elif '--core'in sys.argv:r=core(d,t)
    elif '--training'in sys.argv:r=training(d,sys.argv[3:] or t)
    else:
        r=audit(d,rotate='--rotations'in sys.argv)
        check(r)
    print(json.dumps(r,indent=1))
