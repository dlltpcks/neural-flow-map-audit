"""Robustness of the ordering to different reporting thresholds in the same fields."""
from korean import *
with (root/'numbers'/'severity.csv').open()as h:
 vals={(r['fit'],r['outcome']):r for r in csv.DictReader(h)if r['run']=='all'}
start(1010)
heading('작은 오판을 제외해도 순서가 뒤집힐까?', '같은 유동장 1,572,864개에서 운동에너지가 각 기준을 넘게 증가한 횟수야. 기준 계산에서는 모두 감소했어.')
tx(55,211,'운동에너지 증가 건수',26,fg,True)
point(906,211,mint,10);tx(929,211,'교대학습',25,mint,True)
point(1128,211,amber,10,'s');tx(1151,211,'공동학습',25,amber,True)
def height(v):return 754-80*math.log10(v+1)
for j,thr in enumerate([0,10,50,100]):
 x=310+j*302
 box(x-141,255,x+141,836,panel if thr!=50 else '#172D40')
 tx(x,292,('모든 증가'if thr==0 else f'{thr/10000:g}% 초과'),25,fg,True,'c')
for a in [0,1,10,100,1000,10000,100000]:
 y=height(a);ln(167,y,1357,y,gridline,1.1)
 tx(146,y,f'{a:,}',20,gray,False,'r')
for j,thr in enumerate([0,10,50,100]):
 x=310+j*302
 for k,c,sty,dy in [('J',amber,'s',1),('A',mint,'o',0)]:
  a,b=[int(vals[k+label,'K']['above'+str(thr)]) for label in ('','0')]
  l=x-57;r=x+57
  ln(l,height(a),r,height(b),c,3.7)
  point(l,height(a),c,9,sty);point(r,height(b),c,9,sty)
  tx(l-15,height(a),f'{a:,}',21,c,True,'r')
  tx(r+15,height(b),f'{b:,}',20,c,True)
 tx(x-57,802,'원본',20,gray,False,'c');tx(x+57,802,'제거 후',20,gray,False,'c')
tx(53,886,'0.005%를 넘는 경우만 세면 1건과 25건이, 제거 후에는 34,714건과 220건이 돼.',30,fg,True)
tx(54,935,'각 은닉층에서 유동장이 0일 때를 기준으로 3차 이상 홀수차 반응을 제거했어. 세 학습 쌍의 합계야.',22,gray)
tx(54,975,'세로축은 건수에 1을 더한 뒤 로그 눈금으로 표시했어. 네 기준은 같은 입력을 다시 센 값이므로 합산하지 않아.',21,dim)
close('07_severity_ko')
