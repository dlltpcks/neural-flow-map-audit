"""Earlier inverse study, conditional on the known parent."""
from korean import *
start(882)
heading('가중치의 어느 부분이 바뀌었는지 찾을 수 있을까?', '원본 가중치를 알고, 네 번째 은닉층에서 정해진 종류의 회전만 허용했어. 초기 모델 5개에서 4가지씩 검증했어.')
rows=list(csv.DictReader((root/'numbers/inverse.csv').open()))
obs=read('inverse')
tx(53,216,'알려 준 관측값',24,fg,True)
tx(317,216,'실제 가중치 변화량 대비 복원 오차',24,fg,True)
tx(1370,216,'가장 큰 오차',24,fg,True,'r')
def pos(r):return 324+(math.log10(100*r)+5)/6*828
for j in range(4):
 y=311+99*j+(j//2)*21
 box(40,y-43,1400,y+43,panel,14)
for d in range(-5,2):
 x=pos(10**(d-2))
 ln(x,268,x,683,gridline,1.5)
 tx(x,725,('%.5f'%10.**d).rstrip('0').rstrip('.')+'%',19,gray,False,'c')
for j,lab in enumerate(['v384','c384','v768','c768']):
 y=311+99*j+(j//2)*21
 color=[amber,mint][j%2]
 tx(57,y-15,'최종 속도' if not j%2 else '3차 반응',25,color,True)
 tx(58,y+17,lab[1:]+'개 입력',20,gray)
 points=[q for q in rows if q['lab']==lab];assert len(points)==20
 for i,q in enumerate(points):
  val=float(q['weight'])
  point(pos(val),y+((7*i)%20-9.5)*3.1,color,6.7)
 high=100*obs[lab]['weight']
 tx(1376,y,((f'{high:.6f}' if j%2 else f'{high:.3f}')+'%'),27,color,True,'r')
ln(53,470,1386,470)
ln(53,766,1386,766)
tx(54,802,'왼쪽일수록 정확해. 가로축은 한 칸마다 오차가 10배야. 두 방식 모두 입력 하나에서 물리 좌표 120개를 읽었어.',22,gray)
tx(54,844,'3차 반응을 직접 읽을 수 있어야 이 비교가 가능해. 여러 층이 함께 바뀌거나 원본 모델을 모를 때도 되는지는 알 수 없어.',21,dim)
close('06_inverse_ko')
