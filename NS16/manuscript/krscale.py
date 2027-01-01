"""Korean matched-scale chart, using the 105 re-evaluations."""
from korean import *
start(1046)
heading('신경망을 잘 복원하면 유동도 잘 예측한 걸까?', '초기 실험에서 같은 데이터와 초기값을 쓴 21개 조건을 비교했어. 각 줄의 점은 21개, 흰 선은 평균이야.')
obs=list(csv.DictReader((root/'numbers/scale.csv').open()));totals=read('scale')
arms=['A6','A1','J6','J1','R6']
titles=['교대학습','교대학습','일반 공동학습','일반 공동학습','출력층만 학습']
colors=[mint,sky,amber,pink,'#C8A1FF']
tx(53,212,'학습 방법',24,fg,True)
tx(53,249,'학습 입력의 크기',20,dim)
for j,(name,arm)in enumerate(zip(titles,arms)):
 y=324+98*j
 box(40,y-44,1400,y+44,panel,14)
 tx(57,y-14,name,24,colors[j],True)
 tx(58,y+18,'RMS  '+('1'if arm.endswith('1')else '0.006'),20,gray)
for idx,(x0,x1,ticks,field,head,subtext) in enumerate([
 (288,656,[0,50,100,150],'P','신경망이 유동을 예측한 오차','실제 유동 변화량 기준  ·  %'),
 (856,1224,[.001,.1,10,1000,100000],'C3','3차식이 신경망을 복원한 오차','신경망이 예측한 변화량 기준  ·  %  ·  로그 축')]):
 tx(x0,212,head,25,fg,True)
 tx(x0,249,subtext,19,dim)
 def pos(v):return x0+(x1-x0)*((math.log10(v)+3)/8 if idx else v/190)
 for v in ticks:
  x=pos(v)
  ln(x,280,x,760,'#537085'if v in (100,10)else gridline,1.3)
  tx(x,792,f'{v:g}' if v<1 else f'{v:,}',18,gray,False,'c')
 for j,arm in enumerate(arms):
  y=324+j*98
  points=[q for q in obs if q['arm']==arm]
  assert len(points)==21
  for a,q in enumerate(points):
   x=pos(100*float(q[field]));assert x0<=x<x1
   point(x,y+((a*8)%21-10)*3,colors[j],5.6)
  v=100*totals[arm]['mean'][field]
  x=pos(v);ln(x,y-31,x,y+31,fg,3.0)
  t=f'{v:.2f}%'if not idx else (f'{v:,.0f}%' if v>100 else f'{v:.4f}%')
  tx(1374 if idx else 791,y,t,25,colors[j],True,'r')
ln(52,834,1386,834)
tx(54,888,'출력층만 학습한 모델은 복원하기 가장 쉬웠어. 유동 예측 오차는 90.78%였어.',29,fg,True)
tx(54,945,'왼쪽의 100%는 입력을 그대로 정답으로 냈을 때의 오차야. 양쪽 모두 작을수록 좋아.',23,gray)
tx(54,994,'입력 크기는 학습 때의 정규화 조건이야. 초기 모델 105개를 재평가한 결과이며 주 비교의 12개 모델과 구분했어.',20,dim)
close('05_scale_ko')
