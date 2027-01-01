"""Read-only comparison of a new run's exported ledgers with this release.
Use: python -IB compare.py MODE /path/to/new/run
A difference is a reason to inspect a record. It is not automatically a failed scientific result.
"""
from pathlib import Path
import sys,json,csv,argparse,hashlib
if not __debug__:raise SystemExit('Do not disable assertions.')
ROOT=Path(__file__).resolve().parent
N=ROOT/'manuscript'/'numbers'
MODE={
 'quick':'field_examples.json',
 'draws':'draws.csv samplecheck.json',
 'access':'access.json example_outputs.json',
 'stream':'decisions.csv stream.json',
 'tail':'tail_test.csv tail_test.json',
 'tail64':'tail_precision.json',
 'extended':'extended.json',
 'edits':'heads.csv swaps.csv heads.json collateral.csv regenerated.csv edits.json',
 'training':'training.json curves.csv tensors.csv',
 'secondary':'inverse.csv inverse.json earlier.csv earlier.json scale.csv scale.json',
 'frozen':('audit.json paired.csv parents.csv polynomial.csv precision.json replication.csv pair_filter.csv values.json '
           'waves.csv field_examples.json interaction.csv severity.csv severity.json thresholds.csv decay.csv decay.json '
           'orders.csv orders.json subsets.csv subsets.json subset_flags.csv subset_flags.json tail_test.csv tail_test.json')
}
MODE['full']=' '.join(sorted({k for g in MODE.values()for k in g.split()}|{'rotations.csv'}))
def read(p):
    with p.open('r',encoding='utf8',newline='')as h:
        if p.suffix=='.csv':return list(csv.reader(h))
        return json.load(h)
def first(x,y,p=''):
    if type(x)!=type(y):return p+' (type)'
    if isinstance(x,dict):
        if set(x)!=set(y):return p+' (keys)'
        for k in x:
            if x[k]!=y[k]:return first(x[k],y[k],p+'/'+k)
    elif isinstance(x,list):
        if len(x)!=len(y):return p+' (length)'
        for i,(a,b)in enumerate(zip(x,y)):
            if a!=b:return first(a,b,p+'/'+str(i))
    return p+' expected '+repr(x)[:72]+' found '+repr(y)[:72]
def compare(mode,target):
    if target==ROOT or target==N.parent or not target.is_dir():
        raise ValueError('Give the new output directory containing numbers/ and results/.')
    if (target/'numbers').resolve()==N:raise ValueError('Use a separate run, not the release tables.')
    baseline=read(ROOT/'manifest.json');failed=[];count=0
    for name in MODE[mode].split():
        src=N/name;given=target/'numbers'/name
        ref=baseline['manuscript/numbers/'+name]
        if [src.stat().st_size,hashlib.sha256(src.read_bytes()).hexdigest()]!=ref:raise ValueError('Reference changed: '+name)
        if not given.is_file():failed.append(name+' missing');continue
        a,b=read(src),read(given)
        if mode=='frozen' and name=='audit.json':a.pop('rotations')
        if mode=='frozen' and name=='severity.json':
            # This subset compares every count but does not run the separate per-input stream.
            assert a['bitmaps']==768
            a['bitmaps']=0
        if a!=b:failed.append(name+' '+first(a,b))
        else:count+=1
    if mode=='quick':
        sys.path.insert(0,str(ROOT/'code'))
        import validate
        trial=validate.core(target/'results',['S02'])[0]
        print('Quick check passed, maximum absolute change in the ten core summaries:',max(trial['errors'].values()))
    print(mode, count, 'exported reports matched,',len(failed),'missing or different.')
    for text in failed:print('Difference:',text)
    if failed:raise SystemExit(1)
    print('This compares reported values, not timestamps or the provenance of a run.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=list(MODE));p.add_argument('output',type=Path)
    args=p.parse_args()
    compare(args.mode,args.output.resolve())
