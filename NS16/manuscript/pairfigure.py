from artwork import *
f=Graphic(940,365)
f.txt(0,21,'a    Which pairs are weak?',ink,18,True)
f.txt(452,21,'b    Prediction error on new fields',ink,18,True)
w=list(csv.DictReader(open(root/'numbers/waves.csv')))
f.txt(0,48,'J, S02   ·   60 wave representatives',sub,15)
f.txt(452,48,'Same inputs within each fit, 16,384 per run',sub,15)
q=4.32;xx=12;yy=72
f.rect(xx,yy,60*q,60*q,tone)
for r in w:
 i=int(r['i']);j=int(r['j']);a=int(r['silent']);b=int(r['S02J_rank'])<=326
 if a:f.rect(xx+j*q,yy+i*q,q,q,teal if b else orange)
 if b:f.rect(xx+i*q,yy+j*q,q,q,blue if a else orange)
f.line(xx,yy,xx+60*q,yy+60*q,white,3)
for j,(lab,col)in enumerate([('Physical',teal),('Learned',blue),('Different',orange)]):
 y=yy+33+j*52
 f.rect(293,y-12,15,15,col)
 f.txt(317,y+2,lab,col,15,True)
f.txt(293,280,'313 of 326',ink,17,True)
f.txt(293,304,'overlap',sub,15)
X=lambda a:510+(a-2.1)*830
for v in [2.1,2.2,2.3,2.4,2.5,2.6]:
 f.line(X(v),76,X(v),292,grid);f.txt(X(v),314,f'{v:.1f}%',sub,14,False,'middle')
for i,k in enumerate('AJBG'):
 y=98+56*i;f.txt(463,y+5,k,ink,17,True)
 for j,tag in enumerate(tags):
  m=data['mask'][tag+k]['new']
  a,b,c=[X(m[key]['P']*100)for key in ('_raw','_learned','_physical')]
  l=y+12*(j-1)
  f.line(c,l,a,l,axis,1.4)
  for x,h in [(a,ink),(b,blue),(c,teal)]:f.dot(x,l,4.5,h,white,.9)
for i,(t,c,x)in enumerate([('Original',ink,483),('Learned',blue,631),('Physical',teal,775)]):
 f.dot(x,349,5,c);f.txt(x+14,355,t,c,16,True)
f.end('strength')
