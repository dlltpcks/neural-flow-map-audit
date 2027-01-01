"""Decision-by-decision comparison in the one-step panel, using checked stream totals."""
from korean import *
s=read('stream')
assert s['blocks']==768 and not s['partial']
F=s['families']
n=2*8192*s['blocks']
def cells(t,a,b):return sum(F[t+'_'+a][b])
def total(a,b):return sum(cells(t,a,b)for t in 'AJBG')
m3,x3=total('cubic','fn'),total('cubic','fp')
m7,x7=total('seventh','fn'),total('seventh','fp')
assert m7+x7==0 and total('cubic','gains')==total('seventh','gains')==8914 and m3+x3==110
labels=['A   교대학습','J    공동학습','B   같은 경로의 최저 검증 오차','G   초기 기울기를 이용한 공동학습']
start(1104)
heading('계산기는 신경망의 실수까지 따라 했을까?', '새 유동장 1,572,864개를 네 계열에 넣고, 두 물리량의 증가 여부를 원본 신경망과 하나씩 맞춰 봤어.')
tx(54,210,'원본과 다른 판정',27,fg,True)
tx(312,210,f'전체 {n:,}건 중',25,gray)
for i,(title,num,c)in enumerate([('3차 계산기',m3+x3,amber),('7차 계산기',m7+x7,mint)]):
 x=54+i*678
 box(x,248,x+650,367)
 tx(x+30,306,title,31,fg,True)
 tx(x+617,305,f'{num:,}건',47,c,True,'r')
tx(54,420,'3차 계산기가 달랐던 곳',31,fg,True)
for x,t,c in [(649,'증가를 놓침',pink),(930,'증가를 잘못 추가',sky)]:
 point(x,420,c,9);tx(x+21,420,t,24,gray)
ln(52,468,1388,468)
for x,t in [(52,'원본'),(408,'물리량'),(751,'원본의 증가 판정'),(824,'원본과 다른 판정 수')]:
 tx(x,507,t,22,gray,True,'r'if x==751 else'l')
tx(1373,507,'합계',22,gray,True,'r')
for i,k in enumerate('AJBG'):
 y=565+i*102
 data3=F[k+'_cubic']
 tx(52,y+20,labels[i],22 if i>=2 else 25,fg,True)
 for j,lab in enumerate(['운동에너지','엔스트로피']):
    yy=y+j*42;tx(408,yy,lab,22,gray)
    tx(751,yy,f"{data3['gains'][j]:,}건",23,fg,False,'r')
    m=data3['fn'][j];x=data3['fp'][j]
    for u in range(m+x):point(826+u*12,yy,pink if u<m else sky,6)
    if m+x==0:tx(826,yy,'없음',19,dim)
    tx(1373,yy,str(m+x),24,amber if m+x else gray,True,'r')
 ln(52,y+71,1388,y+71)
tx(54,991,f"원본의 증가 판정 {total('cubic','gains'):,}건에서 3차식은 {m3}건을 놓쳤고, 다른 곳에서 {x3}건을 추가했어.",26,fg,True)
tx(54,1038,'수치해에서는 두 물리량이 늘어난 적이 없어. 따라서 7차 계산기는 원본이 물리적으로 틀린 판정도 모두 재현했어.',23,gray)
tx(54,1078,'점 하나가 다른 판정 한 건이야. 같은 입력을 여러 번 비교했어. B는 J와 같은 학습에서 선택한 다른 시점의 모델이야.',21,dim)
close('11_reconstruction_ko')
