"""Emit pair-level records and audit the physical labels using signed sum/difference enumeration."""
from pathlib import Path
import numpy as np, csv,json,sys,itertools
w=[(i,j) for i in range(0,6)for j in range(-5,6) if i or j>0]
allowed=set(w)|{(-i,-j)for i,j in w}
def silent(m,n):
    a,b=w[m];c,d=w[n]
    if a*d-b*c==0 or a*a+b*b==c*c+d*d:return True
    return not({(a+c,b+d),(a-c,b-d)}&allowed)
def main(top,out):
    rows=[]
    for i,j in itertools.combinations(range(60),2):
        rows.append(dict(i=i,j=j,ax=w[i][0],ay=w[i][1],bx=w[j][0],by=w[j][1],silent=int(silent(i,j))))
    assert len(rows)==1770 and sum(x['silent']for x in rows)==326
    intersection=set(range(1770))
    for tag in ('S02','S03','S04'):
        D=json.loads((top/'waves'/(tag+'.json')).read_text())['rows']
        for letter,k in zip('AJBG',('N1L6','N1LE','N1LC','N1GCP')):
            r=D[k]['mask'];x=np.array(r['strengths'])
            rank=np.argsort(x,kind='stable').argsort(kind='stable')+1
            idx=set(np.flatnonzero(rank<=326));intersection&=idx
            assert idx==set(r['ranks'])
            assert sum(rows[i]['silent']for i in idx)==r['overlap']
            per=D[k]['interactions']['pair']
            assert sum(float(v)>.1 for v in per)==D[k]['interactions']['over']
            for i,a in enumerate(rows):
                for s,y in [('strength',x),('rank',rank),('contrast_error',per)]:
                    a[tag+letter+'_'+s]=y[i]
    print('pairs in common',len(intersection),'silent',sum(rows[i]['silent']for i in intersection))
    assert len(intersection)==310 and sum(rows[i]['silent']for i in intersection)==307
    with (out/'waves.csv').open('x',newline='')as h:
        wr=csv.DictWriter(h,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
