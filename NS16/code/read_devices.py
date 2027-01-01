"""Audit the isolated reconstruction with processor- and graphics-device preparation.
The final polynomial evaluator itself is a separate CPU process in each case.
"""
from pathlib import Path
import sys,json,hashlib
def read(p):return json.loads(p.read_text())
def run(ref,second,cuda,dst):
    tally={};paths=sorted(q.name for q in ref.iterdir()if q.is_dir())
    assert len(paths)==12
    def parts(p):
        rec=read(p/'score.json');stamp=read(p/'commit.json')
        assert rec['commit']==hashlib.sha256((p/'commit.json').read_bytes()).hexdigest()
        assert rec['reference_time']>=stamp['utc']
        return rec,stamp
    for key in paths:
        x,a=parts(ref/key);y,b=parts(second/key);z,c=parts(cuda/key)
        assert x['environment']['device']==y['environment']['device']=='cpu'
        assert z['environment']['device'].startswith('cuda')
        assert {k:v for k,v in a.items()if k!='utc'}=={k:v for k,v in b.items()if k!='utc'}
        assert {k:v for k,v in x.items()if k not in ('commit','reference_time')}=={k:v for k,v in y.items()if k not in ('commit','reference_time')}
        assert a['script']==b['script']==c['script']
        assert all(x[k]==z[k]for k in ('tag','k'))
        for k in ('kernel','driver','numpy','python','torch','design'):
            assert x['environment'][k]==z['environment'][k]
        m={k:abs(x['scores'][k]['E']-z['scores'][k]['E'])for k in ['y2','y3','y5','y7']}
        ie=[];ok=[]
        for i,g in x['gate'].items():
            for j,q in g.items():
                alt=z['gate'][i][j]
                ok.append(q['passes']==alt['passes']==True)
                ie.append(abs(q['I']-alt['I']))
        assert len(ok)==8 and all(ok)
        tally[key]=dict(**m,gate_I=max(ie),cpu_repeat=True,pass_agreement=sum(ok))
    summary=dict(models=len(paths),same=sum(u['cpu_repeat']for u in tally.values()),
            matched=sum(u['pass_agreement']for u in tally.values()),
            max_abs={k:max(r[k]for r in tally.values())for k in ('y2','y3','y5','y7','gate_I')})
    print(summary)
    dst.mkdir(parents=True,exist_ok=True)
    with (dst/'devices.json').open('x')as h:json.dump(dict(**summary,individual=tally),h,allow_nan=False,indent=1)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
