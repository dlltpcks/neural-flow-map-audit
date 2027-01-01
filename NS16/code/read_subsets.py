"""Audit every layer subset in paired order, including all rare decisions."""
from pathlib import Path
import json,hashlib,math,sys,csv,collections
code=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def name(mask):return ''.join(str(i+1)for i in range(4)if mask&(1<<i))or 'none'
def report(root,out):
    tags=['S02','S03','S04'];labels=['A','J']
    keys=sorted(range(16),key=lambda i:(i.bit_count(),name(i)))
    table=[];runs={};consistency=0;comparisons=0;decisions=[]
    for tag in tags:
        d=read(root/'subsets'/(tag+'.json'));arr=d['blocks']
        m=read(root/'orders'/(tag+'.json'))['records']
        assert d['tag']==tag and len(arr)==len(m)==64
        assert sha(code/'subsets_plan.md')==d['plan']
        for k,p in [('kernel','flows.py'),('driver','subsets.py'),('design','design.json')]:
            assert d['header'][k]==sha(code/p)
        for i,(r,o)in enumerate(zip(arr,m)):
            assert r['b']==o['b']==i and r['seed']==o['seed']==4876100000+int(tag[1:])*1000+i
            assert r['sha_draw']==o['source'] and set(r['results'])==set(labels)
            for k,item in r['results'].items():
                a=item['masks'];assert len(a)==16 and list(range(16))==[v['mask']for v in a]
                old=o['pairs'][k]
                for mi,st in [(0,'P'),(15,'C')]:
                    assert a[mi]['digest']==old['masks'][st] and a[mi]['counts']==old['counts'][st]
                    comparisons+=1
                consistency=max(consistency,item['decomposition_error'])
                for mask in keys:
                    e=a[mask]
                    for j in (0,1):
                        n=e['counts'][j]
                        assert n==a[0]['counts'][j]+e['new'][j]-e['gone'][j]
                        assert 0<=n-e['fn'][j]==e['predicted'][j]-e['fp'][j]
                        assert all(0<=e[q][j]<=8192 for q in ('new','gone','counts','predicted','fp','fn'))
                    assert (e['forecast']==e['digest'])==(not sum(e['fp']+e['fn']))
        for k in labels:
            cell={}
            for mask in keys:
                vals=[r['results'][k]['masks'][mask]for r in arr]
                parts={q:math.fsum(v['squares'][q]for v in vals)for q in vals[0]['squares']}
                freq={q:[sum(v[q][j]for v in vals)for j in (0,1)] for q in ('new','gone','counts','predicted','fp','fn')}
                if mask:
                    ind=math.sqrt(parts['err']/parts['shift'])
                    add=math.sqrt(parts['add']/parts['shift'])
                    cos=parts['dot']/math.sqrt(parts['pred']*parts['shift'])
                    assert -1.000001<cos<1.000001
                    if mask.bit_count()==1:assert add==0.
                else:
                    assert not sum(parts.values())
                    ind=add=cos=None
                cell[name(mask)]=dict(**freq,ss=parts,I=ind,sum_error=add,cos=cos)
                for j,c in enumerate('KZ'):
                    n=freq['counts'][j];bad=freq['fp'][j]+freq['fn'][j]
                    verdict='baseline'if mask==0 else 'scarce' if n<20 else'pass'if 10*bad<=n else'fail'
                    if mask:decisions.append(verdict)
                    table.append(dict(tag=tag,fit=k,mask=mask,layers=name(mask),quantity=c,draws=524288,
                        **{q:z[j]for q,z in freq.items()},verdict=verdict,I=ind,sum_error=add,cosine=cos))
            runs[tag+k]=cell
    pooled={}
    for mask in keys:
        key=name(mask)
        a={}
        for k in labels:
            vals=[runs[t+k][key]for t in tags]
            h={q:[sum(v[q][j]for v in vals)for j in (0,1)]for q in ('new','gone','counts','predicted','fp','fn')}
            h.update(maxI=max((v['I']for v in vals)if mask else[0.]),maxAdd=max((v['sum_error']for v in vals)if mask else [0.]))
            a[k]=h
        a['reversal']=[sum(runs[t+'A'][key]['counts'][j]>runs[t+'J'][key]['counts'][j]for t in tags)for j in (0,1)]
        pooled[key]=a
        print(key,*(a[k]['counts']for k in labels),a['reversal'],*[round(a[k]['maxI']*100,3)for k in labels])
    assert len(decisions)==180 and len(table)==192 and comparisons==768
    print('Comparison',consistency,'Max add',max(u[k]['maxAdd']for u in pooled.values()for k in labels),collections.Counter(decisions))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'subsets.json').open('x')as h:
        json.dump(dict(control_error=consistency,rechecked=comparisons,pooled=pooled,runs=runs,
                    decisions=dict(collections.Counter(decisions))),h,indent=1,allow_nan=False)
    with (out/'subsets.csv').open('x',newline='')as h:
        w=csv.DictWriter(h,fieldnames=table[0].keys());w.writeheader();w.writerows(table)
if __name__=='__main__':report(Path(sys.argv[1]),Path(sys.argv[2]))
