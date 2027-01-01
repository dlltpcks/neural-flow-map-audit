"""Korean in-chat charts. Uses only exported numbers. Point NS_KR at the NanumBarunGothic font directory."""
import os,math,sys
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from artwork import *
fontfolder=Path(os.environ['NS_KR'])
dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True,parents=True)
fg='#F3F7FF';gray='#B6C9DC';dim='#8FA9C2';bg='#09121F';panel='#101F31';gridline='#2C4158'
mint='#51E4C4';amber='#FFBE69';sky='#83B2FF';pink='#F09CB6';faint='#15273A'
a2=2
def font(s,b=False):return ImageFont.truetype(str(fontfolder/('NanumBarunGothic'+('Bold'if b else '')+'.ttf')),int(s*a2))
def start(h):
 global H,pic,draw
 H=h;pic=Image.new('RGB',(1440*a2,H*a2),bg);draw=ImageDraw.Draw(pic)
def tx(x,y,t,s=24,c=fg,b=False,a='l'):
 t=t.replace('−','-')
 f=font(s,b);x*=a2;y*=a2
 rect=draw.textbbox((0,0),t,font=f)
 w=rect[2]-rect[0]
 if a=='c':x-=w/2
 elif a=='r':x-=w
 y-=(rect[1]+rect[3])/2
 assert x>=0 and x+w<=pic.width,(t,x,x+w)
 draw.text((int(x),int(y)),t,font=f,fill=c)
def ln(x,y,X,Y,c=gridline,w=1.6):draw.line(tuple(round(v*a2)for v in (x,y,X,Y)),c,max(1,int(a2*w)))
def box(x,y,x1,y1,c=panel,r=16):draw.rounded_rectangle(tuple(round(v*a2)for v in (x,y,x1,y1)),radius=r*a2,fill=c)
def point(x,y,c,r=8,kind='o'):
 drawshape=draw.ellipse if kind=='o'else draw.rectangle
 drawshape(tuple(round(v*a2)for v in (x-r,y-r,x+r,y+r)),fill=c,outline=bg,width=2*a2)
def close(fn):
 pic.resize((1440,H),Image.Resampling.LANCZOS).save(dest/(fn+'.png'))
def heading(title,desc):
 tx(52,59,title,45,fg,True);tx(54,121,desc,25,gray)
 ln(53,164,1386,164)
def outcome():
 start(1040)
 heading('평균 오차가 비슷해도, 같은 계산에 의존할까?','같은 새 입력 1,572,864개를 두 모델에 넣었어. 기준 계산에서는 모든 입력의 운동에너지가 줄었어.')
 for i,(label,k,c,s)in enumerate([('교대학습','A',mint,'o'),('공동학습','J',amber,'s')]):
  x=54+i*683
  box(x,193,x+650,355)
  point(x+39,237,c,10,s);tx(x+63,236,label,28,c,True)
  tx(x+30,301,'예측 오차',23,gray);tx(x+145,301,f"{100*p0(k)['Pmean']:.3f}%",34,fg,True)
  tx(x+331,301,'증가 오판',23,gray);tx(x+616,300,f"{p0(k)['n'][0]:,}건",40,c,True,'r')
 tx(54,416,'각 층에서 3차 이상 홀수차 반응을 조절하면 순서가 뒤집혀',33,fg,True)
 tx(54,462,'아래쪽일수록 오판이 적어. 0건도 보이도록 오판 수에 1을 더해 로그 눈금으로 그렸어.',23,gray)
 Y=lambda v:818-56*math.log10(1+v)
 X=[315,761,1208]
 for a in [0,10,100,1000,10000,100000]:
  y=Y(a)
  ln(165,y,1361,y)
  tx(143,y,f'{a:,}건',20,gray,False,'r')
 for x in X:ln(x,516,x,818,gridline)
 for k,c,s in [('J',amber,'s'),('A',mint,'o')]:
  yy=[p0(k,a)['n'][0]for a in ['','_0','_2']]
  for i in (0,1):ln(X[i],Y(yy[i]),X[i+1],Y(yy[i+1]),c,3.8)
  for i,(x,v)in enumerate(zip(X,yy)):
   y=Y(v);point(x,y,c,10,s)
   xt=[x-24,x+22,x+24][i]
   yt=(y if i!=1 else y+(-8 if k=='A'else -28))
   tx(xt,yt,f'{v:,}',26,c,True,'r'if i==0 else 'l')
 for i,(m,desc)in enumerate(zip(['원본','반응 제거','반응 두 배'],['r = 1','r = 0','r = 2'])):
  tx(X[i],869,m,29,fg,True,'c');tx(X[i],909,desc,20,dim,False,'c')
 ln(53,944,1386,944)
 tx(53,980,'점은 실제 모델의 판정 수야. 선은 세 조건을 비교하기 위해 이었어. 예측 오차는 한 단계 변화량 대비 오차야.',22,gray)
 tx(53,1015,'입력과 초기 은닉 가중치를 짝지은 세 쌍의 결과야. 공동학습은 최적화 방식을 조정했고 두 방식의 학습량은 달라.',20,dim)
 close('01_energy_ko')
def cancellation():
 start(922)
 heading('겉으로는 0에 가까웠던 출력 안에 무엇이 있었을까?','두 파동 쌍이 같은 위치에 반대 방향의 변화를 만들었어. 아래는 공동학습 모델 한 개에서 본 실제 변화율이야.')
 d=data['mask']['S02J']['triad']
 x0=823;f=lambda v:x0+1570*v
 for x in [-.2,-.1,0,.1,.2]:
  ln(f(x),228,f(x),694,gray if not x else gridline,2.6 if not x else 1.4)
  tx(f(x),205,'0'if not x else f'{x:+.1f}'.replace('-','−'),20,gray,False,'c')
 for i,(a,v) in enumerate(zip(['첫째 쌍만 입력','둘째 쌍만 입력','둘 다 입력','첫째 결합만 제거','둘째 결합만 제거'],d['raw']+[d['A']['rate'][-1],d['B']['rate'][-1]])):
  y=276+i*79+int(i>=3)*53;c=gray if i==2 else mint if v>0 else amber
  tx(55,y,a,28,c,True)
  ln(x0,y,f(v),y,c,6);point(f(v),y,c,10)
  tx(f(v)+(24 if v>=0 or i==2 else -24),y,f'{v:+.4f}'.replace('-','−'),29,c,True,'l' if v>=0 or i==2 else 'r')
 ln(53,483,1386,483)
 tx(55,512,'두 쌍을 모두 넣고 내부만 바꾼 결과',21,sky,True)
 tx(54,731,'첫째 결합을 빼면 음의 효과가, 둘째 결합을 빼면 양의 효과가 드러나.',32,fg,True)
 tx(54,788,'기준 계산에서는 두 쌍이 +0.22495와 −0.22495를 만들고 정확도 범위 안에서 서로 상쇄돼.',23,gray)
 tx(54,834,'가로축은 소용돌이 성분 (3, 0)의 실수부가 한 단계 동안 변한 양을 시간 간격으로 나눈 값이야.',21,dim)
 tx(54,874,'S02 · 두 쌍을 합친 예시는 학습 때보다 파동이 적어. 이 사례만으로 모든 입력에서의 성공을 판단할 수 없어.',21,dim)
 close('02_cancellation_ko')
def controls():
 start(937)
 heading('가중치를 바꿔 원하는 판정을 만들 수 있었을까?','모델마다 4개 입력에서 8개 부호를 한꺼번에 맞혀야 해. 칸마다 세 모델에서 네 가지씩, 모두 12번 시도했어.')
 tx(52,213,'숫자는 목표를 모두 맞힌 횟수야. 12번 모두 성공한 경우를 초록색으로 표시했어.',23,mint,True)
 names=['학습 2.8만 개','외부 2.8만 개','외부 210만 개','공통 210만 개','전체 2차 검사']
 names2=['모델별 선택','모델별 선택','모델별 선택','모두 같은 4개','세 번째 열 재판정']
 for j,(t,u)in enumerate(zip(names,names2)):
  x=368+224*j
  tx(x,275,t,24,amber if j==3 else fg,True,'c')
  tx(x,310,u,18,dim,False,'c')
 for i,(k,n)in enumerate([('N1L6','교대학습'),('N1LE','조건부 공동학습'),('N1GCP','기울기 기반'),('N3FC','공동학습 + 64회')]):
  y=340+i*93
  tx(53,y+38,n,23,fg,True)
  for j,z in enumerate(['chain','near','far','common','far']):
   cell=audit['rotations']['cells'][k][z]; h=cell['full_success'if j==4 else 'success']
   x=368+224*j
   box(x-105,y,x+105,y+79,('#17483F' if h==12 else '#1A3442' if h else '#142337'),12)
   tx(x,y+39,f'{h} / 12',31,mint if h==12 else sky if h else gray,True,'c')
 ln(50,730,1388,730)
 tx(52,770,'경계에 가까운 입력을 각자 찾으면 48번 모두 성공했어. 같은 입력 네 개를 쓰면 48번 중 1번이야.',26,fg,True)
 tx(52,824,'모든 조건에서 훈련·검증 34,000개 각각의 제곱 오차와 물리 좌표 120개의 2차 반응을 수치 허용치 안에서 유지했어.',21,gray)
 tx(52,863,'마지막 열은 512개 출력의 2차 반응까지 확인했어. 허용한 출력 이동량은 원본 훈련 오차 크기의 0.75%로 같아.',21,gray)
 tx(52,902,'성공은 선택한 사례의 부호를 제어했다는 뜻이야. 새 입력 전체에서 물리 오류가 줄었다고 볼 수는 없어.',20,dim)
 close('03_quadratic_ko')
if __name__=='__main__':
 outcome();cancellation();controls()
