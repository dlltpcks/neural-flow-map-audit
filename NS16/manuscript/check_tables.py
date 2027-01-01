"""Verify displayed table cells against exported ledgers. Run from the NS16 directory.
No manuscript value is changed. Each numerical comparison uses the last displayed digit.
"""
from pathlib import Path
import sys,json,ast,math,re,collections,csv
from statistics import mean
from decimal import Decimal
if not __debug__:raise SystemExit('Do not disable assertions.')
M=Path(__file__).resolve().parent
def fetch(path):return json.loads(path.read_text(encoding='utf8'))
def get(label):return fetch(M/'numbers'/(label+'.json'))
def read(p):return p.read_text(encoding='utf8')
def blocks():
    out={}
    for p in sorted(M.glob('*.typ')):
        doc=read(p)
        if p.stem=='sample' or '#section(' not in doc:continue
        sections=doc.split('#tab(')[1:]
        for s in sections:
            rows=s.split('\n#caption(')[0].split('\n')
            nr=int(re.search(r'#caption\("Table (\d+)\.',s).group(1))
            assert nr not in out,nr
            caption=ast.literal_eval(rows[0].rsplit(',(',1)[0])
            t=[]
            for row in rows[1:]:
                if row.startswith('('):
                    v=ast.literal_eval(row[:row.rindex('")')+2])
                    assert len(v)==len(caption),(nr,v)
                    t.append(v)
            assert t,(p,s[:40])
            out[nr]=t
    return out
T=blocks(); good=collections.Counter();bad=[];covered=set()
def clean(s):
    return s.replace('−','-').replace(',','').replace('×','x').replace(' ','').replace('x10','e').translate(str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻','0123456789-'))
def match(n,i,c,v,upper=False):
    cell=T[n][i][c]
    if isinstance(v,str):ok=clean(v)==clean(cell)
    else:
        b=clean(cell)
        try:
            y=Decimal(b.strip('%'))
        except Exception as e:raise ValueError(n,i,c,b,v)from e
        div=100. if '%'in b else 1.
        step=10.**y.as_tuple().exponent/div
        display=float(y)/div;delta=display-v
        ok=(delta>=-1.e-9*step and delta<=1.0000001*step) if upper else abs(delta)<=.5000001*step
        if isinstance(v,int):ok=(display==v)
    if ok:good[n]+=1;covered.add((n,i,c))
    else:bad.append(dict(table=n,row=i+1,column=c+1,displayed=cell,source=v,upper=upper))
def group(n,i,c,*v):
    for j,u in enumerate(v):match(n,i,c+j,u)
def check(code):
    a=get('audit');v=get('values');tags=v['cohorts'];prec=get('precision');heads=get('heads');e=get('edits')
    scores=v['core'];fresh=v['fresh'];poly=v['polynomial']
    labels=list('AJBG');assert set(labels)==set(v['mapping'])
    for i,k in enumerate(labels):
        keys=[t+k for t in tags]
        t=[fresh[r]for r in keys]
        group(1,i,1,*[mean(scores[j][z]for j in keys)for z in ('V','P')],mean(r['P']for r in t),*[sum(r['n'][q]for r in t)for q in (0,1)])
        masks=[v['mask'][r]for r in keys];hits=[r['hit']for r in masks]
        limits=str(min(hits))if min(hits)==max(hits)else str(min(hits))+'–'+str(max(hits))
        group(4,i,1,limits,*[mean(m['new']['_'+q]['P']for m in masks)for q in ('raw','learned','physical','terminal')])
        for j,D in enumerate(('3','7')):
            vals=[poly[r]for r in keys]
            group(7,i,1+3*j,*[max(r['scores']['y'+D][x]for r in vals)for x in ('C','E')],max(max(r['I'][D])for r in vals))
        counts=a['events']['totals']['stress'][v['mapping'][k]]
        group(9,i,1,*[counts[z][0][h]for h in (0,1)for z in ('actual','fp','fn')],sum(sum(counts[q][1])for q in ('fp','fn')))
        p=prec['families'][k]
        group(14,i,1,*[p[j]for j in ('ordered','novel','Pdiff','E2','E3','E7')])
        group(15,i,1,*[p[j]for j in ('P64','P32','Psep','Pker','E32','Eker')])
    for i,k in enumerate('AJ'):
        for j,l in enumerate(('','_0','_2')):
            t=[fresh[u+k+l]for u in tags]
            group(2,3*i+j,1,mean(r['P']for r in t),*[sum(r['n'][q]for r in t)for q in (0,1)])
    for i,k in enumerate('AJG'):
        t=[v['radial'][u+k] for u in tags]
        for j in range(2 if i==2 else 4):
            group(3,4*i+j,2,*[sum(r['counts'][0][j][0][z] for r in t)for z in (0,2,3)],mean(r['I'][0][j]for r in t))
    tr=fetch(code/'train_reference.json');gr=fetch(code/'gradient_reference.json')
    for i,tag in enumerate(tags):
        q=v['history'][tag]
        group(5,i,1,*[scores[tag+j]['P']for j in labels],q['match'][-1],q['best']['LC'][0])
        for j,phase in enumerate(('IC','LI','LC','GC1','GCE','GCP')):
            s=tr[tag]['stages'][phase]if j<3 else gr[tag][phase]['config']
            group(6,j,1,s['steps'],s['lh'if j<3 else'lr'],s['lb'],s['la'])
        b=v['paired'][tag]
        for n,obs in enumerate(b['tests']):
            group(10,n*3+i,2,*[c[n] for c in b['cells'][1:]],obs['diff'],'{:.0f} to {:.0f}'.format(*obs['ci']))
    r=a['rotations'];m=r['checks']
    for i,h in enumerate([r['max_loss'],max(m['sv'],m['gram']),m['source'],m['project2'],m['full2']]):match(8,i,2,h,upper=True)
    f=get('field_examples')['K_J']
    assert f['row']==6367 and f['seed']==4876102000
    for i,label in enumerate(['solver','parent','degree2','add_local','add_cross','degree3','degree7','forecast0','remove','double']):
        group(11,i,1,*[(f['solver']if label=='solver'else f['choices'][a][label])[j]for j in (0,1)for a in 'AJ'])
    for i,u in enumerate(('chain','abs','near','far','common')):
        h=e['arms'][u]
        group(12,i,1,h['n'],*[h['sums'][k] for k in ('word_hit','miss3','miss7')],h['max']['held_I3'],h['max']['held_I7'])
    for i,e1 in enumerate(('untrained','trained')):group(13,i,1,*prec['all_probes'][e1])
    sc=get('scale')
    for i,k in enumerate(('A6','A1','J6','J1','R6')):
        x=sc[k];group(16,i,1,1 if k.endswith('1')else .006,*[x['mean'][v]for v in ('P','C3','E3')],x['better'],x['C_pass'])
    early=get('earlier')
    for i,k in enumerate(('S','G','W','T','VN03','XL2','A10')):
        x=early[k];group(17,i,1,x['n'],*[x['average'][v]for v in ('P','C3','E3')],x['max_E3'])
    for i,k in enumerate(labels+['J64']):
        q=heads['head'][k];group(18,i,1,*[q[z]for z in ('n','mean_head','max_on','max_q','within','sufficient')])
    h=heads['cross'];group(19,0,1,h['J'],h['J64head']);group(19,1,1,h['J64hidden'],h['J64'])
    inv=get('inverse')
    for i,k in enumerate(('c384','v384','c768','v768','free1024')):
        q=inv[k];group(20,i,1,int(k[-3:])if i<4 else 1024)
        group(20,i,3,q['weight'],q['change'],str(q['hits'])+' / 20')

    with (M/'numbers'/'severity.csv').open(encoding='utf8')as stream:
        totals={(r['fit'],r['outcome']):r for r in csv.DictReader(stream)if r['run']=='all'}
    for j,m in enumerate('KZ'):
        for i,k in enumerate(['A','J','A0','J0']):
            x=totals[k,m];group(22,j*4+i,2,*[float(x[a])for a in ('median','maximum')],
                             *[int(x['above'+str(c)])for c in (10,50,100)])

    if 21 in T:
        s=get('stream');assert not s['partial'] and s['blocks']==768
        cases=[(k,w)for w in ['cubic','r0','r2']for k in ('AJBG' if w=='cubic'else'AJG')]
        for i,(k,w) in enumerate(cases):
            z=s['families'][k+'_'+w]
            group(21,i,2,*[z[key][j]for j in [0,1]for key in ['gains','fp','fn']],z['E' if w=='cubic'else'I'])
        assert len(cases)==len(T[21])
    if 24 in T:
        x=list(get('access').values())
        names=['N1L6','N1LE','N1LC','N1GCP']
        assert len(x)==3
        for i,k in enumerate(names):
            cells=[('quadratic','C'),('cubic','C'),('cubic','E'),('reverse','C')]
            group(24,i,1,*[max(q['endpoint'][k]['scores'][v][l]for q in x)for v,l in cells])
            assert max(q['endpoint'][k]['diff']['E']for q in x)<2.4e-7
        for i,k in enumerate(names+['N1L6_128']):
            h=[q['tap'][k] for q in x]
            group(25,i,1,sum(a['layers']for a in h),sum(a['branches']for a in h),
                    max(a['C']for a in h),max(a['I']for a in h))
        assert x[0]['tap']['N1L6']['branches']==1
        for i,q in enumerate(x):
            group(26,i,1,*[a[0]for a in q['counts']])
            assert q['earlier']['IC']['step']==[2600,2480,2440][i]
        for i,k in enumerate(names+['N3FC']):
            h=[q['flow'][k]['estimate']for q in x]
            assert [a['advection']>0 for a in h]==[True,True,False]
            group(27,i,1,mean(abs(a['advection'])for a in h),mean(a['nu']for a in h),
                  max(abs(a['nu']/.0025-1)for a in h))
    if 29 in T:
        sub=get('subsets')['pooled']
        labs=['none','1','2','3','4','12','13','14','23','24','34','123','124','134','234','1234']
        for i,key in enumerate(labs):
            row=sub[key]
            group(29,i,1,*[row[k]['counts'][j]for j in (0,1)for k in 'AJ'])
            if i:group(29,i,5,*[row[k]['maxI']for k in 'AJ'])
            group(29,i,7,*row['reversal'])
    if 28 in T:
        g=get('orders')['groups']
        for i,(fit,k)in enumerate([('A','C'),('J','C'),('A','T'),('J','T')]):
            r=g[fit]
            comp='C_CT'if k=='C'else'T_P'
            metric='Tnear'if k=='C'else'T'
            group(28,i,2,r['P'][k],*r['counts'][k],*r['discordant'][comp],r['maximum'][metric])
    if 23 in T:
        trn=get('training')
        for i,k in enumerate(('training','gradient','continuation')):
            r=trn[k]
            group(23,i,1,r['datasets'],sum(h['endpoint']for h in r['checks']),r['validation_points'],r['arrays'])
            assert sum(h['n']for h in r['checks'])==r['validation_points']

if __name__=='__main__':
    code=Path(sys.argv[1])if len(sys.argv)>1 else M.parent/'code'
    check(code)
    info=dict(comparisons=sum(good.values()),unique_cells=len(covered),by_table=dict(sorted(good.items())),issues=bad)
    print(json.dumps(info,ensure_ascii=False))
    if bad:raise SystemExit(1)
    assert sorted(good)==sorted(T)
    if len(sys.argv)>2:
        with Path(sys.argv[2]).open('x')as h:json.dump(info,h,allow_nan=False,indent=1)
