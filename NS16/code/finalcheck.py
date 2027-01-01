"""Strict, independent ledger checks for repeat runs. Run without -O.
A fresh run can also use the individual reports when strict cross-machine identity is not expected.
"""
from pathlib import Path
import hashlib,io,zipfile,json,argparse,datetime,csv,sys,math
import numpy as np
import validate as vv
if not __debug__:raise SystemExit('Checks require assertions. Do not use -O.')
home=Path(__file__).resolve().parent
load=vv.load
h=vv.hashfile
labels={'N1L6':'A','N1LE':'J','N1LC':'B','N1GCP':'G','N3FC':'J64'}
models=list(labels)[:4]
tags=['S02','S03','S04']
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def record(fp,x):
    txt=json.dumps(x,allow_nan=False,indent=1)+'\n'
    fp.parent.mkdir(parents=True,exist_ok=True)
    if fp.is_file():assert fp.read_text()==txt,fp
    else:
        with fp.open('x') as f:f.write(txt)
def table(fp,rows):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows);txt=stream.getvalue()
    if fp.is_file():assert fp.read_text()==txt
    else:
        with fp.open('x',newline='')as f:f.write(txt)
def runs(src,zpath,opts,cohort):
    out={};curves=[];selected=[]
    refs=load(home/'train_reference.json');gref=load(home/'gradient_reference.json')
    design=load(home/'design.json');archive=load(home/'archive.json')
    modes={'training':('L6','IC','LI','LC'),'gradient':('GC1','GCE','GCP'),'continuation':('FC',)}
    for mode in opts:
        src0=src/mode
        log=[];num=0;narr=0;sets=0;accuracy=[];rmax=0
        for tag in cohort:
            match=load(src0/(tag+'_done.json'))
            tune=refs[tag];cur={}
            driver=h(home/('training.py' if mode=='training'else 'auxfit.py'))
            assert driver==match['driver'],(mode,'unexpected code version')
            for split in (['train','val','test']if mode=='training' else ['train','val']):
                test=[tune['data'][split][k]for k in ('coeff','x','y')]
                assert match[split]['digests']==test and match[split]['exact']
                sets+=1
            for phase in modes[mode]:
                item=load(src0/(tag+'_'+phase+'.json'))
                ref=tune['curves'][phase] if mode=='training'else gref[tag][phase]['curve']
                assert item['curve']==ref and len(ref)==item['n']==item['identical'] and item['max_abs']==0,(mode,tag,phase)
                assert all(math.isfinite(y)for x,y in ref) and len(set(x for x,y in ref))==len(ref)
                st,val=min(ref,key=lambda v:v[1]);cur[phase]=(st,val)
                assert item['best']==([val,st]if mode=='training'else [st,val]),phase
                curves.extend(dict(path=mode,run=tag,phase=phase,local_step=x,P=y)for x,y in ref)
                log.append(dict(run=tag,phase=phase,n=len(ref),minimum_step=st,minimum=val,endpoint=ref[-1][0]))
                num+=len(ref)
            if mode=='training':
                r=match['selection'];assert r==tune['match']and match['match']
                gap,phase,step=min((abs(math.log(y/cur['L6'][1])),p,x)for p in ['LI','LC']for x,y in tune['curves'][p])
                assert abs(r[0]-gap)<1.e-13 and [phase,step]==r[2:],tag
                fit=match['results'];assert set(fit)==set(models[:3])
                choices={'N1L6':cur['L6'][0],'N1LE':step,'N1LC':cur['LC'][0]}
            elif mode=='gradient':
                fit={'N1GCP':match['results']};choices={'N1GCP':cur['GCP'][0]}
            else:
                fit={'N3FC':match['results']};choices={'N3FC':64}
            for k,ans in fit.items():
                if k=='N3FC':
                    with zipfile.ZipFile(zpath)as z:
                        data=z.read(tag+'_N3FC.npz')
                        assert hashlib.sha256(data).hexdigest()==json.loads(z.read('witnesses.json'))['fc'][tag]['sha256']
                        model=io.BytesIO(data)
                else:
                    info=design[tag]['models'][k];model=home/info['file']
                    assert h(model)==info['sha256']
                with np.load(model,allow_pickle=False)as f:
                    expected={p+str(i):digest(f[p+str(i)])for i in range(5) for p in ('w','b')}
                assert ans['exact']==10 and ans['max_abs']==0 and expected==ans.get('digests',ans.get('hashes')),(tag,k,ans['exact'])
                if mode=='training':
                    rmax=max(rmax,abs(ans['P']-archive[tag][k]['P']));assert rmax<1e-10
                selected.append(dict(tag=tag,fit=labels[k],source=mode,local_step=choices[k],exact_tensors=len(expected)))
                narr+=len(expected)
        out[mode]=dict(datasets=sets,validation_points=num,arrays=narr,checks=log)
        if mode=='training':out[mode]['test_max_abs']=rmax
    return out,curves,selected

def precision(src,cohort):
    ans={}
    for tag in cohort:
        q=load(src/'detail'/tag/'report.json');other=load(src/'other'/(tag+'.json'))
        assert other['minimum']>=509
        for k in models:
            d=q['records'][k];p=load(src/'detail'/tag/(k+'.json'))
            assert p==d
            v=other['models'][k]
            assert max(d['lev_diff'],d['affine_diff'])<1e-7
            assert all(hh['match']and hh['latest']<1e-7 for hh in d['decile'].values())
            assert all(e<1e-7 for mode in d['drifts'].values()for e in mode.values())
            assert max(v['deltas'].values())<1e-7
            obs=ans.setdefault(labels[k],[])
            obs.append(dict(tag=tag,affine=d['affine'],lev=d['leverage'],tail=d['decile'],fp=d['precision'],sep=v['precision'],
                       alt=v['scores'],pairs=v['regroup'],prec_diff=max(e for mode in d['drifts'].values()for e in mode.values())))
    stats={}
    for name,r in ans.items():
        assert len(r)==len(cohort)
        avg=lambda f:float(np.mean([f(x)for x in r]))
        stats[name]=dict(P64=avg(lambda a:a['sep']['P64']),Psep=avg(lambda a:a['sep']['P32']),
          P32=avg(lambda a:a['fp']['held32']['P']),Pker=avg(lambda a:a['fp']['kernel0']['P']),
          Esep=max(a['sep']['E32']for a in r),E32=max(a['fp']['held32']['E']for a in r),
          Eker=max(a['fp']['kernel0']['E']for a in r),mismatch=np.sum([a['fp']['held32']['mismatch']for a in r],0).tolist(),
          ker_mismatch=np.sum([a['fp']['kernel0']['mismatch']for a in r],0).tolist(),readout=avg(lambda a:a['alt']['trained'][-1]),
          ordered=avg(lambda a:a['pairs']['seen']),novel=avg(lambda a:a['pairs']['novel']),Pdiff=avg(lambda a:a['pairs']['interaction']),
          E2=max(a['pairs']['E2']for a in r),E3=max(a['pairs']['E3']for a in r),E7=max(a['pairs']['E7']for a in r))
    items=sum(ans.values(),[])
    return dict(families=stats,records=ans,largest_difference=max(x['prec_diff']for x in items),
           linear=[op(x['affine']for x in items)for op in [min,max]],tail={key:dict(worst=max(x['tail'][key]['E90']for x in items),
           positives=np.sum([x['tail'][key]['positive']for x in items],0).tolist(),
           mistakes=np.sum([x['tail'][key][bit]for x in items for bit in ['FP','FN']],0).tolist())for key in ['y3','y7']},
           fourth_DF=[op(x['lev'][-1]for x in items)for op in (min,max)],
           all_probes={key:np.asarray([x['alt'][key]for x in items]).mean(0).tolist()for key in items[0]['alt']})

def edits(src,cohort):
    from collections import defaultdict
    by=defaultdict(list);kept=[];matches=0
    for tag in cohort:
        active=load(src/'screen'/(tag+'.json'))
        assert active['n']==22 and set(active['sites'])==set(labels)
        for k in labels:
            name=tag+'_'+k
            held=load(src/'collateral'/(name+'.json'))['arms']
            assert set(held)==set(active['sites'][k])
            for a,idx in active['sites'][k].items():
                assert active['checks'][k][a];matches+=1
                g=load(src/'regenerated'/name/(a+'.json'))
                r=load(src/'surgery'/name/(a+'.json'))
                assert r['rows']==idx==g['rows']and g['parent']==k==r['parent']and g['mode']==a==r['mode']
                assert len(g['records'])==len(r['records'])==len(held[a])==4
                for i,(u,v,w) in enumerate(zip(r['records'],g['records'],held[a])):
                    fields=['valid','full2','success','strict','matched','target','prior_status']
                    assert u['status_agrees']and v['status_agrees'] and u['valid']
                    assert all(u[key]==v[key]for key in fields)
                    assert w['joint']==int(u['success'])
                    assert np.array_equal(np.asarray(u['signed'])>0,w['directions'])
                    changes=int(np.sum((np.asarray(u['signed'])>0)!=(np.asarray(v['signed'])>0)))
                    row=dict(run=tag,fit=labels[k],arm=a,word=i,word_hit=int(u['success']),full_hit=int(u['success']and u['full2']),
                      basic=int(v['valid']),max_loss=max(v['hi']),max_Q=v['checks']['project2'],max_full=v['checks']['full2'],
                      I3=v['I3'],weight_diff=v['weight_gap'],margin_diff=vv.diff(u['signed'],v['signed']),individual_sign_changes=changes,
                      Pshift=abs(w['change']),worst=abs(w['held_max']),avg_loss=w['held_mean'],kept=w['within'],
                      held_I2=w['I']['2'],held_I3=w['I']['3'],held_I7=w['I']['7'],miss3=w['misread']['3'],miss7=w['misread']['7'],
                      anchored3=w['flips']['3'],anchored7=w['flips']['7'])
                    kept.append(row);by[a].append(row)
    assert len(kept)==4*matches==88*len(cohort)
    def stats(rows):
        sums={k:sum(t[k]for t in rows)for k in ('word_hit','full_hit','basic','individual_sign_changes','miss3','miss7','anchored3','anchored7')}
        cols=['max_loss','max_Q','max_full','I3','weight_diff','margin_diff','Pshift','worst','kept','held_I2','held_I3','held_I7']
        hi={k:max(t[k]for t in rows)for k in cols}
        return dict(n=len(rows),sums=sums,max=hi,avg_loss_median=float(np.median([t['avg_loss']for t in rows])),
                    minI2=min(t['held_I2']for t in rows))
    return dict(reselected_lists=matches,all=stats(kept),arms={a:stats(v)for a,v in by.items()}),kept

def decision(tag,k,where,method,count,fp,fn):
    for j,end in enumerate(['K','Z']):
        n=count[j];delta=fp[j]+fn[j]
        yield dict(tag=tag,fit=labels[k],sample=where,method=method,quantity=end,gains=n,FP=fp[j],FN=fn[j],
              verdict='scarce'if n<20 else('pass'if delta*10<=n else 'fail'))
def read_stream(src,cohort):
    from collections import defaultdict,Counter
    decisions=[];ledger={};pooled=defaultdict(list);num=0;partial=False
    stamp={'kernel':'flows.py','pack':'compile_and_test.py','driver':'stream.py','worker':'worker.py',
           'evaluator':'standalone.py','design':'design.json'}
    codes={key:h(home/name)for key,name in stamp.items()}
    for tag in cohort:
        for k in models:
            folder=src/'stream'/(tag+'_'+k)
            if not (folder/'total.json').exists()and args.completed:
                partial=True;continue
            p=src/'replication'/tag;counts=load(p/'total.json')['table']
            total=load(folder/'total.json');pairs=[]
            signatures=set()
            for block in range(64):
                fn='b%02d.json'%block;lock=folder/('lock%02d.json'%block)
                rec=load(folder/fn);verify=load(lock);panel=load(p/fn);id0=rec['identity']
                assert panel['n']==8192 and panel['block']==block==rec['block']
                assert rec['commit']==h(lock) and rec['ref']==h(p/fn)
                assert all(id0[s]==u for s,u in codes.items())and id0['parent']==k
                assert id0['compiled']==verify['compiled']
                assert datetime.datetime.fromisoformat(verify['when'])<=datetime.datetime.fromisoformat(rec['scoring'])
                signatures.add(verify['inputs'])
                assert rec['actual']==panel['table'][k]['n']and rec['err_ref']==panel['table'][k]['err']
                pairs.append(rec);num+=1
            assert len(signatures)==64 and len(set(t['identity']['compiled']for t in pairs))==1
            assert total['samples']==524288 and total['counts']==counts[k]['n']
            for variant in (['cubic','seventh']if k=='N1LC'else ['cubic','seventh','r0','r2']):
                q=total[variant]
                edit=variant.startswith('r')
                n=counts[k+'_'+variant[1]]['n']if edit else total['counts']
                for bit in ('fp','fn'):
                    assert q[bit]==np.asarray([b[variant][bit]for b in pairs]).sum(0).tolist()
                sq=sum(b[variant]['delta']for b in pairs)
                if edit:score={'I':math.sqrt(sq/sum(b[variant]['motion']for b in pairs))}
                else:score={key:math.sqrt(sq/sum(b[prop]for b in pairs))for key,prop in [('C','norm'),('E','err_ref')]}
                assert all(math.isclose(q[field],u,rel_tol=1.e-14,abs_tol=1.e-15)for field,u in score.items())
                decisions.extend(decision(tag,k,'fresh',variant,n,q['fp'],q['fn']))
                pooled[labels[k]+'_'+variant].append(dict(gains=n,fp=q['fp'],fn=q['fn'],**score))
            stored=load(src/'stress'/(tag+'_'+k)/'total.json')
            for j,which in enumerate(('cubic','seventh')):
                decisions.extend(decision(tag,k,'stress',which,stored['actual'][0],stored['fp'][j],stored['fn'][j]))
            ledger[tag+'_'+labels[k]]=total
    assert ledger and (args.completed or num==64*4*len(cohort))
    overall={}
    for key,rows in pooled.items():
        stats={k:np.sum([x[k]for x in rows],0).tolist()for k in ('gains','fp','fn')}
        overall[key]=dict(runs=len(rows),**stats,**{k:max(q[k]for q in rows)for k in ('C','E','I')if k in rows[0]})
    verdicts={p+'_'+s:dict(Counter(u['verdict']for u in decisions if u['method']==s and u['sample']==p))
              for p in ('fresh','stress') for s in ('cubic','seventh','r0','r2')if p=='fresh'or s in ('cubic','seventh')}
    return dict(blocks=num,partial=partial,models=ledger,families=overall,verdicts=verdicts),decisions

if __name__=='__main__':
    P=argparse.ArgumentParser(description=__doc__)
    P.add_argument('results',type=Path);P.add_argument('output',type=Path)
    P.add_argument('--rotations',type=Path)
    P.add_argument('--tags',nargs='+',choices=tags,default=tags)
    P.add_argument('--completed',action='store_true',help='diagnostic only, include finished stream runs')
    checks=['training','gradient','continuation','edits','stream','precision']
    P.add_argument('--only',nargs='+',choices=checks,default=checks)
    args=P.parse_args()
    src=args.results;dest=args.output;cohort=args.tags;todo=args.only
    dest.mkdir(exist_ok=True,parents=True)
    assert len(set(cohort))==len(cohort)
    paths=[x for x in todo if x in checks[:3]]
    if paths:
        data,curves,chosen=runs(src,args.rotations,paths,cohort)
        record(dest/'training.json',data);table(dest/'curves.csv',curves);table(dest/'tensors.csv',chosen)
        for k,x in data.items():print(k,{i:u for i,u in x.items() if i!='checks'})
    if 'precision'in todo:
        data=precision(src,cohort);record(dest/'precision.json',data)
        print('precision',data['largest_difference'],'tail',data['tail'])
    if 'edits'in todo:
        data,rows=edits(src,cohort);record(dest/'edits.json',data);table(dest/'regenerated.csv',rows)
        print('edit comparison',data['all'])
    if 'stream'in todo:
        data,rows=read_stream(src,cohort);record(dest/'stream.json',data);table(dest/'decisions.csv',rows)
        print('stream blocks',data['blocks'],'verdicts',data['verdicts'])
