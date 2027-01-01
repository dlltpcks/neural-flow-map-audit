"""Recomputed S02 observation-only interpolation for a first, fixed held-out input."""
import korean as c
from interpolate import pair,z,diverge,mx
import numpy as np
c.start(1064)
c.heading('출력만 보고도 신경망이 틀린 위치를 맞힐 수 있을까?', 'S02의 첫 번째 복원 시험 사례야. 점 하나가 격자 한 칸이고, 색은 가로 방향 속도의 변화나 오차를 뜻해.')
for i,(label,color) in enumerate([('교대학습 A',c.mint),('공동학습 J',c.amber)]):
    y=302+i*300
    c.tx(42,y+65,label,30,color,True)
    c.tx(43,y+126,'남은 차이',23,c.gray)
    c.tx(42,y+176,'%.2f%%'%(pair[i][1]*100),40,c.fg,True)
for j,(label,sub) in enumerate([('정답의 변화량','수치해 − 입력'),('신경망의 오차','원본 − 수치해'),
        ('복원식의 오차','3차식 − 수치해'),('둘 사이의 차이','3차식 − 원본')]):
    x=236+296*j;center=x+128
    c.tx(center,219,label,28,c.fg,True,'c')
    c.tx(center,264,sub,23,c.gray,False,'c')
    for i in [0,1]:
        y=302+i*300
        for a,b in np.ndindex(16,16):
            c.box(x+b*16,y+a*16,x+b*16+15,y+a*16+15,diverge(z[i,j,a,b]/mx[j],True),0)
    c.tx(center,893,'±%.3g'%mx[j],23,c.gray,False,'c')
c.ln(45,931,1394,931)
c.tx(47,969,'파랑은 음수, 주황은 양수야. 가운데 두 열은 눈금이 같아. 마지막 열은 약 %.0f배 확대했어.'%(mx[1]/mx[3]),25,c.fg)
c.tx(47,1018,'모델당 인공 입력 590,721개와 출력으로 복원했어. 남은 차이는 두 속도 성분에서 원본 오차 대비 잔차의 크기야.',23,c.gray)
c.close('08_endpoint_ko')
