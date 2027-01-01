"""How many edited layers are needed to flip a sign on each newly positive field?"""
from artwork import *
stats=read('subset_flags')
keys=[(k,j)for j in [0,1]for k in ['A','J']]
def values(k,j):
  g=stats['groups'][k];n=g['new'][15][j]
  items=[row[j] for row in g['minimum']]
  assert n==sum(items)and n>0
  return n,items
def render():
  f=Graphic(936,289)
  f.txt(0,20,'New increases',ink,17,True)
  f.txt(224,20,'Total',ink,16,True,'end')
  for i,nm in enumerate(['One layer','Two layers','Three layers','Four layers']):
    f.txt(335+168*i,20,nm,ink,16,True,'middle')
  for row,(key,j)in enumerate(keys):
    N,counts=values(key,j);y=62+58*row
    col=cols[key]
    if row%2==0:f.line(0,y-29,936,y-29,grid,1.6)
    f.txt(1,y+6,key,col,17,True)
    f.txt(24,y+6,('Energy','Enstrophy')[j],ink,16)
    f.txt(224,y+6,f'{N:,}',ink,16.2,True,'end')
    for i,count in enumerate(counts):
      left=263+168*i;w=144;p=count/N
      f.txt(left,y-2,f'{count:,}',ink,15.7,True)
      f.txt(left+w,y-2,f'{100*p:.1f}%',sub,15.3,False,'end')
      f.rect(left,y+10,w,9,tone)
      f.rect(left,y+10,w*p,9,col)
  f.line(0,269,936,269,grid,1.6)
  f.end('crossings')
if __name__=='__main__':render()
