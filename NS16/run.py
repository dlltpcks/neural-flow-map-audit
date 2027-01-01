"""Run the NS16 replication. There are no downloads and no writes to the supplied evidence.
See README.md for claims, compute and comparison tolerances. Run with ordinary Python, never -O.
"""
import argparse,sys,os,subprocess,hashlib,json,tempfile,zipfile,shutil,csv
from pathlib import Path
if not __debug__:raise SystemExit('Do not disable assertions.')
ROOT=Path(__file__).resolve().parent
CODE=ROOT/'code'
ART=ROOT/'manuscript'
N=ART/'numbers'
TAGS=('S02','S03','S04')
CODES=('N1L6','N1LE','N1LC','N1GCP')
def load(p):return json.loads(p.read_text(encoding='utf8'))
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def files(manifest):
    paths=set()
    for name,data in manifest.items():
        path=ROOT/name
        assert path.resolve().is_relative_to(ROOT)and path.is_file()and not path.is_symlink(),path
        assert path.stat().st_size==data[0]and digest(path)==data[1],name
        paths.add(name)
    assert paths
    print('Package SHA256 checks passed for',len(paths),'files.')
def archive_paths(extra):
    m=load(ROOT/'archives.json')
    names={}
    for k,f in m.items():
        path=extra/k
        if path.exists():
            if not (path.is_file() and path.stat().st_size==f[0] and digest(path)==f[1]):
                raise ValueError(f'{path} failed its size or SHA256 check. Expected {f[0]} bytes, SHA256 {f[1]}. Check the copy and point --archives to a directory with the matching release files.')
            with zipfile.ZipFile(path)as z:
                assert len(z.namelist())==len(set(z.namelist()))
            names[k]=path
            print('Verified additional archive',k)
    return {k[5:-4]:names.get(k)for k in m}
def launch(script,*argv,cpu=False,silent=False,folder=CODE):
    a=[sys.executable,'-B','-u',str(folder/(script+'.py')),*map(str,argv)]
    env=os.environ.copy()
    for x in ['PYTHONPATH','PYTHONOPTIMIZE','NS_UNTIL','NS_STRICT','NS_THREADS','NS_CHUNK','NS_DEVICE','NS_BLAS']:
        env.pop(x,None)
    env.update(PYTHONNOUSERSITE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',NUMEXPR_NUM_THREADS='1')
    if cpu:env.update(CUDA_VISIBLE_DEVICES='',NS_DEVICE='cpu',NS_THREADS='2')
    print('Running',script,*map(str,argv),flush=True)
    subprocess.run(a,cwd=folder,check=True,env=env,stdout=subprocess.DEVNULL if silent else None)
def audit(out,r,a):
    """Recreate the numerical reports from recorded block data and check the main tables."""
    n=out/'numbers';n.mkdir()
    launch('validate',r,'--rotations',silent=True)
    launch('reportdata',r,n,'--rotations')
    launch('pairdata',r,n)
    launch('read_effects',r,n)
    launch('read_heads',r,n)
    launch('read_margins',r,n)
    launch('interactions',r,n)
    launch('read_access',r,n)
    launch('read_decay',r,n)
    launch('read_extended',r,n)
    launch('read_orders',r,n)
    launch('read_subsets',r,n)
    launch('read_subset_flags',r,n)
    launch('read_tail',r,n)
    launch('read_tail_precision',r,r,n)
    launch('read_devices',r/'polynomial',ROOT/'evidence'/'notes'/'cpu_repeat',ROOT/'evidence'/'notes'/'gpu_check',n)
    flags=['--rotations',a['rotations']]if a['rotations']else['--only','training','gradient','precision','edits','stream']
    launch('finalcheck',r,n,*flags)
    if not a['rotations']:
        print('External J64 checkpoint file omitted. Skipped its byte comparison.')
    overrides={'audit.json','values.json','precision.json','edits.json','heads.json','stream.json','training.json','severity.json','access.json','decay.json','extended.json','orders.json','subsets.json','subset_flags.json','devices.json','tail_test.json','tail_precision.json'}
    for name in sorted(overrides):
        l=load(n/name);ref=load(N/name)
        if name=='training.json'and not a['rotations']:ref.pop('continuation')
        assert l==ref,('Different ledger',name)
    for name in ['paired.csv','parents.csv','polynomial.csv','rotations.csv','pair_filter.csv','replication.csv','waves.csv',
                 'heads.csv','swaps.csv','collateral.csv','regenerated.csv','decisions.csv','severity.csv','thresholds.csv','interaction.csv','decay.csv','orders.csv','subsets.csv','subset_flags.csv','tail_test.csv']:
        assert (n/name).read_text()==(N/name).read_text(),name
    for filename,source in [('curves.csv','path'),('tensors.csv','source')]:
        def parse(path):
            with path.open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))
        ref=parse(N/filename)
        if not a['rotations']:ref=[x for x in ref if x[source]!='continuation']
        assert parse(n/filename)==ref,filename
    launch('audit_extras',r,N)
    launch('check_tables',CODE,folder=ART)
    launch('check_findings',folder=ART)
    print('Archived metrics and internal checks reproduced. No training or numerical simulation here.')
def paths(mode,parent,extra):
    if parent.exists():raise FileExistsError('Choose a fresh output directory: '+str(parent))
    if mode in ['frozen','stream','edits','training','secondary','access','full']:
        if mode in ['edits','training','full']:assert extra['rotations'],'Missing NS16_rotations.zip'
        if mode in ['secondary','full']:
            for k in ('earlier','scale','inverse'):assert extra[k],k
        import torch
        assert torch.cuda.is_available(),'This mode requires a CUDA device.'
    parent.mkdir(parents=True)
    r=parent/'results';n=parent/'numbers'
    for p in (r,n):p.mkdir()
    return r,n
def run(mode,parent,extra):
    r,n=paths(mode,parent,extra)
    z=extra['rotations']
    if mode=='quick':
        launch('core',r,'S02',cpu=True)
        launch('validate',r,'--quick',cpu=True)
        launch('inspect_fields',n,cpu=True)
        print('One complete S02 test split, all four maps, plus individual worked examples.')
        return
    if mode in ('frozen','full'):
        for script in ['core','compile_and_test','couplings','other','radial','detail']:
            launch(script,r,cpu=(script=='compile_and_test'))
        for panel in ('stress','dose'):launch('events',panel,r)
        launch('inspect_fields',n,cpu=True)
        launch('make_example',n,parent/'example',cpu=True)
    if mode in ('frozen','stream','full'):launch('newpanel',r)
    if mode in ('draws','full'):
        reference=ROOT/'evidence'/'results'if mode=='draws'else r
        launch('samplecheck',reference,n)
        for f in ['draws.csv','samplecheck.json']:assert (n/f).read_text()==(N/f).read_text(),f
    if mode in ('access','full'):
        launch('endpoint',r)
        launch('precedents',r)
        launch('read_access',r,n)
        launch('example_outputs',r,n)
    if mode in ('stream','full'):launch('stream',r)
    if mode in ('frozen','full'):
        launch('margins',r)
        launch('decay',r)
        launch('read_decay',r,n)
        launch('orders',r)
        launch('read_orders',r,n)
        launch('subsets',r)
        launch('read_subsets',r,n)
        launch('subsets_verify',r)
        launch('read_subset_flags',r,n)
        launch('read_margins',r,n,*(['--no-stream']if mode=='frozen'else []))
        launch('interactions',r,n)
    if mode in ('tail','frozen','full'):
        if mode=='tail':
            shutil.copytree(ROOT/'evidence'/'results'/'orders',r/'orders')
        launch('tail_test',r,cpu=True)
        launch('read_tail',r,n,cpu=True)
    if mode in ('tail64','full'):
        ref=ROOT/'evidence'/'results'if mode=='tail64'else r
        launch('tail_precision',ref,r,cpu=True)
        launch('read_tail_precision',ref,r,n,cpu=True)
    if mode in ('extended','full'):
        if mode=='extended':
            shutil.copytree(ROOT/'evidence'/'results'/'margins',r/'margins')
        launch('extended',r,cpu=True)
        launch('read_extended',r,n,cpu=True)
    if mode in ('edits','full'):
        for name in ('screen','surgery','regenerate','collateral','heads'):launch(name,z,r)
        launch('read_effects',r,n)
        launch('read_heads',r,n)
    if mode in ('training','full'):
        launch('training',r,*TAGS)
        launch('auxfit','gradient',r,*TAGS)
        launch('auxfit','continuation',r,z,*TAGS)
    if mode in ('secondary','full'):
        launch('prior',extra['earlier'],r,'--report',n)
        launch('scale',extra['scale'],r,'--report',n)
        launch('signs256',extra['earlier'],ROOT/'extra'/'Signs256_S01.npz',r)
        launch('invert',extra['inverse'],r,'--report',n)
        launch('audit_extras',r,N,'--history')
    if mode in ('frozen','full'):
        opts=['--rotations']if mode=='full'else[]
        launch('validate',r,*opts,silent=True)
        launch('reportdata',r,n,*opts)
        launch('pairdata',r,n)
    if mode=='full':
        launch('finalcheck',r,n,'--rotations',z)
    elif mode=='training':
        launch('finalcheck',r,n,'--rotations',z,'--only','training','gradient','continuation')
    elif mode=='edits':launch('finalcheck',r,n,'--only','edits')
    elif mode=='frozen':launch('finalcheck',r,n,'--only','precision')
    elif mode=='stream':
        # This final ledger also needs the stress outcomes to check the two samples separately.
        launch('events','stress',r)
        launch('finalcheck',r,n,'--only','stream')
    print('Completed',mode,'with comparison records in',parent)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['audit','quick','draws','extended','tail','tail64','frozen','training','stream','edits','secondary','access','full'])
    p.add_argument('--archives',type=Path,default=ROOT.parent,help='Directory with additional NS16_*.zip files')
    p.add_argument('--output',type=Path,help='A NEW directory for the calculation. Required except in audit mode.')
    a=p.parse_args();files(load(ROOT/'manifest.json'))
    e=archive_paths(a.archives.resolve())
    if a.mode=='audit':
        with tempfile.TemporaryDirectory()as q:audit(Path(q),ROOT/'evidence'/'results',e)
    else:
        if not a.output:p.error('--output NEW_DIRECTORY is required for this mode')
        run(a.mode,a.output.resolve(),e)
if __name__=='__main__':main()
