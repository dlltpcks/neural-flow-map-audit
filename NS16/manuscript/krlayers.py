"""Korean figure with no imported cell counts."""
from korean import *
from crossings import values
start(1172)
heading('몇 층의 3차항을 빼야 새 오류가 생겼을까?', '원본이 증가로 예측하지 않았지만, 네 층에서 모두 뺐을 때 증가로 예측한 입력만 모았어.')
tx(54,211,'네 층의 조합 16가지를 모두 계산한 뒤, 같은 오류를 일으키는 가장 적은 층 수로 입력을 한 번씩 셌어.',25,gray)
for j,measure in enumerate(['운동에너지','엔스트로피']):
 y=251+380*j
 box(50,y,1390,y+355,panel,22)
 tx(80,y+53,measure,31,fg,True)
 for c,lab in enumerate(['1개 층','2개 층','3개 층','4개 층']):
    center=462+c*254
    tx(center,y+57,lab,25,gray,True,'c')
 ln(81,y+90,1359,y+90,gridline)
 for i,(k,lab,col)in enumerate([('A','교대학습',mint),('J','공동학습',amber)]):
    v=y+153+i*129
    count,numbers=values(k,j)
    tx(84,v-12,lab,28,col,True)
    tx(84,v+30,f'새 오판 {count:,}건',22,gray)
    for c,num in enumerate(numbers):
        p=num/count;left=355+c*254
        tx(left,v-10,f'{100*p:.1f}%',29,col,True)
        tx(left+210,v-10,f'{num:,}건',21,fg,False,'r')
        box(left,v+21,left+210,v+35,gridline,4)
        if p>0:box(left,v+21,left+210*p,v+35,col,min(4,105*p))
 ln(82,y+219,1358,y+219,gridline)
na,a=values('A',0);nb,b=values('J',0)
tx(54,1045,f'에너지 오판 중 한 층만 바꿔도 드러난 비율은 교대학습 {100*a[0]/na:.1f}%, 공동학습 {100*b[0]/nb:.1f}%야.',30,fg,True)
tx(54,1100,'막대는 각 행 전체에서 차지하는 비율이야. 한 층에서 드러나지 않은 오판도 여러 층의 작은 변화가 더해지면 생길 수 있어.',22,gray)
tx(54,1140,'같은 유동장 1,572,864개를 사용했어. 두 모델의 오판 수와 오판이 생긴 입력은 서로 달라.',21,dim)
close('10_layers_ko')
