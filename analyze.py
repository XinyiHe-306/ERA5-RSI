import matplotlib; matplotlib.use("Agg")
from pathlib import Path
import json,hashlib,csv,ast
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
import os
os.chdir(Path(__file__).resolve().parent)
root=Path('records') if Path('records').exists() else next(Path('../results').glob('*formal*'))
f=Path('图表');f.mkdir(exist_ok=True)
def save(name,rows):
 with open(f/(name+'.csv'),'w',encoding='utf-8-sig') as out:csv.writer(out).writerows(rows)
D=json.load(open(root/'unified_comparison/comparison_all.json'))
R=list(D['runs'].values())
rows=[['组','最佳轮','三模式MSE','遮挡','MSE','强风RMSE','普通RMSE','峰值MAE','峰值Bias','强风格点','峰值时次']]
for i,r in enumerate(R):
 for k in ['spatial','variable','level']:
  v=r['validation'][k];rows.append([i,r['best_epoch'],r['three_mode_mean_mse'],k,v['mse'],*v['wind'].values()])
save('五组复评',rows)
tab=[['组','代','轮','分支','来源','文件','SHA256','权重','算子标签','综合收益','通过','胜出','拒绝原因','倍率','新增规则数']]
hist=[]; gens=[]
for d in sorted(root.glob('exp*')):
 h=json.load(open(d/'history.json'));hist.append(h)
 xs=list(map(json.loads,open(d/'rsi_decisions.jsonl')));gens.append(xs)
 assert len(h)==160 and len(xs)==15
 for x in xs:
  for b in x['branches'][1:]:
   name='gen%02d_'%x['generation']+b['branch_id']+'.py';src=(d/'harnesses_archive'/name).read_bytes()
   assert hashlib.sha256(src).hexdigest()==b['harness_sha256'] and b['status']=='ok'
   ast.parse(src);dec=b['decision']
   tab.append([d.name[:4],x['generation'],x['epoch'],b['branch_id'],b['source_backend'],name,b['harness_sha256'],b['wind_weight'],','.join(b['operators']),dec['composite_gain'],dec['accepted'],b['branch_id']==x['selected_branch_id'],','.join(dec['reject_reasons']),x['step_multiplier_after'],len(x['newly_synthesized_verifier_rules'])])
assert len(tab)==136
save('候选审计',tab)
save('逐轮验证',[['Epoch','Exp2','Exp3','Exp4']]+[[i+1,*[h[i]['selection_mse'] for h in hist]] for i in range(160)])
font=next((z for z in fm.fontManager.ttflist if z.name in ['Hiragino Sans GB','PingFang SC','Noto Sans CJK SC','STHeiti']),None)
if font:plt.rcParams['font.family']=font.name
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'font.size':11,'axes.edgecolor':'#aac2cb','text.color':'#173349'})
col=['#81939e','#4072aa','#087b73','#cf6028','#75549c']
def fig(n,height=3):
 return plt.subplots(1,n,figsize=(9.6,height),layout='constrained')
def finish(name):
 plt.savefig(f/(name+'.png'),dpi=220);plt.close()
_,aa=fig(2)
for a,start in zip(aa,[0,120]):
 for i,h in enumerate(hist):
  a.plot(range(start+1,161),[v['selection_mse'] for v in h[start:]],color=col[i+2],label='Exp'+str(i+2))
 a.grid(axis='y',alpha=.22);a.set_xlabel('Epoch');a.set_title('三模式平均验证 MSE' if not start else '末 40 轮局部放大')
aa[0].legend();finish('训练曲线')
_,aa=fig(2,3.1)
for a,m in zip(aa,['spatial','variable']):
 data=np.array([r['validation'][m]['wind']['extreme_vector_rmse_m_s'] for r in R])
 y=(1-data[1:]/data[0])*100;a.bar(range(4),y,color=col[1:]);a.axhline(0,color='grey',lw=.8);a.set_ylim(-1.1,4.9)
 for j,v in enumerate(y):a.text(j,v+.12 if v>0 else v-.48,f'{v:+.2f}%',ha='center')
 a.set_xticks(range(4),['Exp'+str(i) for i in range(1,5)]);a.set_title('空间遮挡' if m=='spatial' else '变量遮挡')
finish('强风改善')
_,a=fig(1,3.1)
for i,xs in enumerate(gens):
 for x in xs:
  a.scatter(x['generation'],2-i,s=190,c=col[i+2] if x['adopted_new_harness'] else '#dee7eb',marker='s')
a.set_yticks([0,1,2],['Exp4','Exp3','Exp2']);a.set_xticks(range(1,16));a.set_ylim(-.6,2.6);a.set_xlabel('决策代次（每 10 轮一次）');a.set_title('彩色表示换用新损失，灰色表示保留原策略');finish('采纳轨迹')
_,a=fig(1,2.5)
for i,xs in enumerate(gens):a.step(range(16),[1.6]+[x['step_multiplier_after'] for x in xs],where='post',label='Exp'+str(i+2),color=col[i+2],ls=[':','-','--'][i],lw=2)
a.legend(ncol=3);a.set_xticks(range(16));a.set_ylim(1.05,1.7);a.set_ylabel('搜索倍率 c');a.set_xlabel('决策代次');finish('倍率')
print(font.name if font else None,rows[1:4])
