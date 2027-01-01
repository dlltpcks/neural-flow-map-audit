"""Controlled removal of each component measured on the same paired input panel."""
from korean import *
r=read('orders')['groups']
data=[('P','원본'),('T','5차 이상 홀수항만'),('C','3차항만'),('CT','두 성분 모두')]
start(1028)
heading('어느 성분을 지우면 두 모델의 순위가 바뀔까?', '같은 유동장 1,572,864개를 사용했어. 두 물리량 모두 실제로는 감소해. 그래프는 증가로 잘못 예측한 횟수야.')
point(66,214,mint,10);tx(90,214,'교대학습',26,mint,True)
point(300,214,amber,10,'s');tx(325,214,'공동학습',26,amber,True)
tx(1384,214,'점이 왼쪽에 있을수록 오판이 적어',23,gray,False,'r')
for i,(name,title)in enumerate(data):
 y=433+95*i
 tx(52,y,title,24,fg if i!=2 else sky,True)
tx(53,317,'각 층에서 뺀 성분',24,gray,True)
for j,title in enumerate(('운동에너지','엔스트로피')):
 x=269+j*571
 box(x,268,x+545,821,panel)
 tx(x+24,313,title,32,fg,True)
 box(x+9,579,x+536,668,'#1A314C',9)
 chart=lambda v:x+31+314*(math.log10(v)-1)/4
 tx(x+409,315,'교대',22,mint,True,'c')
 tx(x+493,315,'공동',22,amber,True,'c')
 for v in (10,100,1000,10000,100000):
    a=chart(v)
    ln(a,366,a,765,gridline,1.25)
    tx(a,790,f'{v:,}',17,gray,False,'c')
 for i,(name,label)in enumerate(data):
    y=433+95*i
    a,b=[r[m]['counts'][name][j]for m in ('A','J')]
    assert 10<=min(a,b) and max(a,b)<=100000
    ln(chart(a),y,chart(b),y,'#738AA1',3.4)
    point(chart(a),y,mint,10);point(chart(b),y,amber,9,'s')
    tx(x+409,y,f'{a:,}',22,mint,True,'c')
    tx(x+493,y,f'{b:,}',22,amber,True,'c')
tx(53,875,'3차항만 지워도 교대학습 모델의 오판이 공동학습 모델보다 많아졌어.',32,fg,True)
tx(54,933,'각 층에서 입력 유동장이 0일 때를 기준으로 반응을 나눴어. 3차항을 지우면 뒤쪽 층의 입력도 달라져.',23,gray)
tx(54,979,'세 학습 쌍을 합친 결과야. 가로축은 한 칸마다 10배씩 커지고, 오른쪽 열의 두 숫자가 실제 건수야.',22,dim)
close('09_orders_ko')
