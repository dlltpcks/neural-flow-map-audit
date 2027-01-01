"""Cross-check the principal statements against the separate numerical exports.
These are explicit assertions for this version, not acceptance tests for new models.
"""
from pathlib import Path
import csv,json,math
if not __debug__:raise SystemExit('Do not use optimized Python for this audit.')
M=Path(__file__).resolve().parent
N=M/'numbers'
def get(k):return json.loads((N/(k+'.json')).read_text())
def table(k):
    with (N/(k+'.csv')).open(encoding='utf-8',newline='')as f:return list(csv.DictReader(f))
def main():
    v,a,e,p=[get(k)for k in ('values','audit','edits','precision')]
    t=v['cohorts'];assert t==['S02','S03','S04']
    reg=a['fresh'];f=reg['table'];d=v['fresh']
    names=v['mapping']
    assert reg['size']==1572864 and reg['cells']==[[1572634,1569956],[28,201],[201,2260],[1,447]]
    assert all(g['N']==(49152 if k.endswith(('_terminal','_physical','_learned'))else 1572864) for k,g in f.items())
    assert {(v['paired'][tag]['N'])for tag in t}=={524288}
    for tag in t:
        r=v['paired'][tag]
        assert r['cells'][1][0]<r['cells'][2][0] and r['cells'][1][1]<r['cells'][2][1]
        assert r['tests'][0]['log10p']<math.log10(4.6e-7)and r['tests'][1]['log10p']< -95
        for j in (0,1):assert d[tag+'A_0']['n'][j]>d[tag+'J_0']['n'][j]
        for code in 'AJBG':
            q=d[tag+code];cap=d[tag+code+'_cap']
            assert cap['n']==[0,0]
            assert v['core'][tag+code]['QsumErr']<1.e-10
    for code in 'AJBG':
        m=names[code];assert f[m]['projectedK']==f[m]['n'][0]
        assert abs(f[m+'_cap']['Pmean']-f[m]['Pmean'])<.000002
    for key,m in v['mask'].items():
        q=m['new'];reduction=1-q['_learned']['P']/q['_raw']['P']
        assert .06145<=reduction<.06805 and q['_physical']['P']<q['_learned']['P']
        assert m['split']['all']['F']<.01355 and m['split']['quiet']['F']<.4975
    assert max(x['split']['over']for x in v['mask'].values())==374
    assert max(x['split']['quiet']['F']for x in v['mask'].values())>=.4965
    bound=max(h for x in v['temporal'].values()if 'dose'in x for h in x['dose']['I'])
    assert round(bound*100,3)==2.245,bound
    cuts=a['controls']['cuts']
    assert len(cuts)==12 and sorted(set(q['n']for q in cuts))==[4084,4087,4089]
    assert sum(r['discrepancies']for r in cuts)==104 and not sum(r['discrepancies_with_pair']for r in cuts)
    assert max(q['ctrl_raw']for q in cuts)<1.382e-5 and max(q['ctrl_supported']for q in cuts)<5.04e-14
    assert max(q['main_gap']for q in cuts)<2.80e-11
    R=get('field_examples')['K_J']
    assert R['row']==6367 and R['tag']=='S02' and R['block']==0
    for code in 'AJ':
        m=R['choices'][code]
        assert abs(m['parent'][0]-sum(m['K_error_terms'])-R['solver'][0])<1.e-7
        assert all(abs(x-y)<1.e-4 for x,y in zip(m['degree7'],m['parent']))
    assert R['choices']['J']['K_error_terms'][1]<R['choices']['A']['K_error_terms'][1]
    for k in 'KZ':
        cur=[r for r in table('interaction')if r['measure']==k]
        assert len(cur)==3 and all(float(row[name+'_lo'])>0 for row in cur for name in ('base_J_minus_A','removed_A_minus_J','interaction'))
        for row in cur:
            assert sum(int(row['bin%02d'%j])for j in range(16))==524288
            assert int(row['draws'])==100000
            assert math.isclose(float(row['base_J_minus_A'])+float(row['removed_A_minus_J']),float(row['interaction']))
    bank=table('draws');rpt=get('samplecheck')
    assert len(bank)==len(set(q['seed']for q in bank))==rpt['distinct_seeds']==1068
    assert rpt['even_key_collisions']==0 and rpt['confirmed_draw_digests']==201
    assert sum(int(r['rows'])for r in bank)==rpt['N']==11922624
    assert max(b['absolute']for b in rpt['normalization'].values())<1.12e-16
    edits=table('regenerated')
    sums=e['all']['sums']
    assert e['reselected_lists']==66 and len(edits)==264==len({(x['run'],x['fit'],x['arm'],x['word'])for x in edits})
    for k,val in sums.items():assert sum(int(r[k])for r in edits)==val
    assert [sums[k]for k in ('basic','word_hit','full_hit','miss3','miss7','anchored3','anchored7','individual_sign_changes')]==[264,123,47,6,0,1,0,0]
    for arm,n,h,fh in [('chain',60,0,0),('abs',60,51,15),('near',48,23,7),('far',48,48,24),('common',48,1,1)]:
        q=e['arms'][arm]
        assert q['n']==n and q['sums']['word_hit']==h and q['sums']['full_hit']==fh
        runs=[x[arm]for x in a['rotations']['cells'].values()if arm in x]
        assert sum(x['success']for x in runs)==h and sum(x['full_success']for x in runs)==fh
    z=e['all']['max']
    assert z['weight_diff']<=1.61e-7 and z['margin_diff']<=8.82e-12 and z['kept']==4
    assert z['Pshift']<=.000156 and z['worst']<=.0818 and z['held_I3']<=.0171 and z['held_I7']<=2.30e-7
    assert a['rotations']['n']==a['rotations']['agreements']==264
    assert a['controls']['passes']==96 and a['events']['blocks']==1824
    pp=p['families']
    assert pp['A']['P64']>pp['J']['P64'] and pp['A']['P32']<pp['J']['P32'] and pp['A']['Psep']<pp['J']['Psep']
    assert [sum(x['mismatch'][i]for x in pp.values())for i in range(2)]==[10,13]
    assert not any(sum(x['ker_mismatch'])for x in pp.values())
    assert all(x['positives']==[2,43]and x['mistakes']==[0,0]for x in p['tail'].values())
    assert p['tail']['y3']['worst']<.01814 and p['tail']['y7']['worst']<8.30e-9
    assert min(p['fourth_DF'])>511.99
    masks=table('waves')
    assert len(masks)==1770 and sum(int(r['silent'])for r in masks)==326
    keys=[x for x in masks[0]if x.endswith('_rank')]
    same=[r for r in masks if all(int(r[k])<=326 for k in keys)]
    assert len(keys)==12 and len(same)==310 and sum(int(r['silent'])for r in same)==307
    if (N/'extended.json').exists():
        x=get('extended')
        assert [x[k]for k in ('rows','positive','controls','miss','unexpected')]==[9377,8914,768,0,0]
        assert x['positive']==sum(sum(f[names[k]]['n'])for k in 'AJBG')
        assert len(x['details'])==12 and {m['bits']for m in x['details'].values()}=={64}
        assert x['max_abs_ppm']<3.80e-7 and x['min_ppm']>.00455 and x['max_preactivation']<1.46
    if (N/'decay.json').exists():
        y=get('decay');g=y['groups']
        assert y['blocks']==1536 and len(table('decay'))==64 and y['max_abs_drift']<y['min_abs_gap']
        assert abs(y['minimum_decrease_ppm']-49.99875)<.000001
        assert [round(-max(q[j]for q in y['worst_solver_ppm'].values()),2)for j in (0,1)]==[81.61,245.99]
        for code,item in g.items():
            suffix='_'+code[1]if len(code)>1 else ''
            assert item['all']['positive']==f[names[code[0]]+suffix]['n']
        for label,pair in dict(A=[466,1072],J=[2072,4121],A0=[168019,15600],J0=[10487,6242],A2=[0,43],J2=[319,2689]).items():
            assert g[label]['all']['decay']==pair
        for tag in t:
            for j in (0,1):
                assert g['A'][tag]['decay'][j]<g['J'][tag]['decay'][j]
                assert g['A0'][tag]['decay'][j]>g['J0'][tag]['decay'][j]
    devices=get('devices')
    assert devices['models']==devices['same']==12 and devices['matched']==96
    assert devices['max_abs']['y7']<1.44e-10 and devices['max_abs']['gate_I']<5.15e-11
    if (N/'tail_test.json').exists():
        u=get('tail_test');assert len(table('tail_test'))==18 and len(u['traces'])==6
        scale=u['maxima']['T']
        assert scale['I3']==1 and abs(scale['I5']-.02886)<.000005 and abs(scale['I7']-.000120)<5.e-7
    if (N/'tail_precision.json').exists():
        y=get('tail_precision')
        assert len(y['rows'])==6 and all(h['n']==2048 for h in y['rows'])
        q=y['maxima']
        assert q['I3']==1 and abs(q['I5']-.02886)<.000005 and abs(q['I7']-.0000283)<5.e-8
        assert q['drift']<.000120 and q['drift_alternate']<.000120
    if (N/'orders.json').exists():
        o=get('orders');stats=o['groups']
        assert o['rechecked']==768 and o['different']==0 and len(table('orders'))==24
        for k,h in stats.items():
            for condition,suffix in [('P',''),('CT','_0')]:
                assert f[names[k]+suffix]['n']==h['counts'][condition]
            assert h['discordant']['T_P']==[0,0]
            assert h['maximum']['mix']<9.72e-8 and h['maximum']['I_C']<.02243 and h['maximum']['T']<.00019
        for tag in t:
            for j in (0,1):
                for setting in ('P','C','T','CT'):
                    n,m=[o['runs'][tag+k]['counts'][setting][j]for k in 'AJ']
                    assert n!=m and (n>m)==(setting in ('C','CT'))
    if (N/'subsets.json').exists():
        r=get('subsets');cells=table('subsets')
        assert r['rechecked']==768 and len(cells)==192 and len(r['pooled'])==16
        assert sum(r['decisions'].values())==180
        for record in cells:
            n=int(record['counts']);bad=int(record['fp'])+int(record['fn'])
            verdict='baseline'if record['layers']=='none'else'scarce'if n<20 else'pass'if 10*bad<=n else'fail'
            assert record['verdict']==verdict
            if verdict!='baseline':assert float(record['I'])>=0 and float(record['sum_error'])>=0
        for tag in t:
            for k in 'AJ':
                for mask,no in [('none','P'),('1234','C')]:
                    assert r['runs'][tag+k][mask]['counts']==o['runs'][tag+k]['counts'][no]
        for k in 'AJ':
            assert abs(r['pooled']['1234'][k]['maxI']-stats[k]['maximum']['I_C'])<1.e-10
        assert r['decisions']=={'pass':180}
        orderset=r['pooled']
        for key,h in orderset.items():
            if key=='none':continue
            if len(key)>=2 or key in ('1','3','4'):assert h['reversal'][0]==3
            else:assert h['reversal'][0]==1
            if len(key)==1:assert h['reversal'][1]==0
            if len(key)==2:assert h['reversal'][1]<3
            if len(key)>=3:assert h['reversal'][1]==3
        allscores=[q for q in cells if q['verdict']=='pass']
        worst=max(allscores,key=lambda x:(int(x['fp'])+int(x['fn']))/int(x['counts']))
        assert [worst[u]for u in ['tag','fit','layers','quantity','counts','fp','fn']]==['S03','A','2','K','89','2','1']
        assert abs(max(float(q['I'])for q in allscores)-.02796)<.000005
        assert abs(max(float(q['sum_error'])for q in allscores)-.00019)<.000005
    if (N/'subset_flags.json').exists():
        fl=get('subset_flags')
        assert fl['records']==6144 and fl['decisions']==100663296 and not fl['mismatches']
        assert len(table('subset_flags'))==192
        for key,z in fl['runs'].items():
            for i in range(16):
                layers=''.join(str(j+1)for j in range(4)if i&(1<<j)) or 'none'
                m=r['runs'][key][layers]
                assert m['counts']==z['positive'][i] and m['new']==z['new'][i]
            for j in range(2):assert sum(ix[j]for ix in z['minimum'])==z['new'][15][j]
        for label,counts,fn in [('A',[1375,11498,31853,43370],[46,3]),('J',[490,371,296,194],[0,0])]:
            group=fl['groups'][label]
            assert [q[0] for q in group['minimum']]==counts and sum(counts)==group['new'][15][0]
            assert group['sum_fp'][15]==[0,0] and group['sum_fn'][15]==fn
    if (N/'stream.json').exists():
        s=get('stream');v=get('severity');trn=get('training')
        assert s['blocks']==768 and len(s['models'])==12 and not s['partial']
        assert v['blocks']==1536 and v['bitmaps']==768 and not v['different_bitmaps'] and not v['different_counts']
        for k,u in s['families'].items():
            m,change=k.split('_');suffix='' if change in ('cubic','seventh')else'_'+change[-1]
            assert f[names[m]+suffix]['n']==u['gains']
            if change=='seventh':assert sum(u['fp'])==sum(u['fn'])==0
            assert all(u[q]<.10 for q in ('E','I','C')if q in u)
        assert sum(sum(h['fp'])+sum(h['fn']) for k,h in s['families'].items() if k.endswith('_cubic'))==110
        assert sum(sum(h['fp']) for k,h in s['families'].items() if k.endswith('_cubic'))==78
        assert sum(sum(h['fn']) for k,h in s['families'].items() if k.endswith('_cubic'))==32
        assert [s['models'][t+'_A']['counts'][0] for t in ('S02','S03','S04')]==[10,8,11]
        assert trn['training']['test_max_abs']<3.82e-17
        choices=table('decisions');assert len(choices)==132
        for row in choices:
            n=int(row['gains']);bad=int(row['FP'])+int(row['FN'])
            assert row['verdict']==('scarce'if n<20 else 'pass'if 10*bad<=n else'fail')
        assert sum(v['arrays']for v in trn.values())==150 and sum(v['validation_points']for v in trn.values())==2538
        assert len(table('curves'))==2538 and len(table('tensors'))==15
    print('Checked paired signs and contrasts, severity subsets, readout, event panels, errors, protected edits and selected controls.')
if __name__=='__main__':main()
