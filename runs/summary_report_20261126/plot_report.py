"""Plot saved empirical summaries; no model loading or experiment execution."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
g = json.loads((root/'g2_review.json').read_text(encoding='utf-8'))
a = json.loads((root/'numerical_review.json').read_text(encoding='utf-8'))
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
    'axes.spines.top':False, 'axes.spines.right':False, 'svg.fonttype':'none'})
blue, amber, grey = '#3765A0', '#C2862B', '#A5ABB2'

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout='constrained')
values = [493/512,156/200,98/128]
labels = [f'GSM8K corrected{chr(10)}n=512',f'MATH B G1{chr(10)}n=200',f'MATH B G2{chr(10)}n=128']
axes[0].bar(range(3), np.array(values)*100, color=[grey,blue,blue], width=.6)
for i,v in enumerate(values): axes[0].text(i,v*100+2,f'{v:.1%}',ha='center')
axes[0].set(xticks=range(3),xticklabels=labels,ylim=(0,108),
    title='Frozen actor accuracy (different datasets)',ylabel='Main-chain accuracy (%)')
coverage = [216/512,199/200,1.]
axes[1].bar(range(3),np.array(coverage)*100,color=[grey,blue,blue],width=.6)
for i,v in enumerate(coverage): axes[1].text(i,v*100+2,f'{v:.1%}',ha='center')
axes[1].set(xticks=range(3),xticklabels=['GSM8K old rule','MATH B G1','MATH B G2'],
    ylim=(0,110),title='Questions with at least 2 candidates',ylabel='Question coverage (%)')
bottom=np.zeros(2)
for vals,label,color in [([21/758,44/256],'All incorrect',grey),
                         ([35/758,38/256],'Mixed',amber),([702/758,174/256],'All correct',blue)]:
    yy=np.array(vals)*100
    axes[2].bar([0,1],yy,bottom=bottom,color=color,label=label,width=.6)
    for i,v in enumerate(yy):
        if v>4: axes[2].text(i,bottom[i]+v/2,f'{v:.1f}%',ha='center',va='center',
            color='white' if color==blue else '#202020')
    bottom+=yy
axes[2].set(xticks=[0,1],xticklabels=['GSM8K corrected','MATH B G2'],ylim=(0,100),
    title='Four-sibling outcomes',ylabel='Sampled nodes (%)')
axes[2].legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=3,fontsize=8)
fig.suptitle('Completed probes | descriptive comparisons, not learning curves | 2026-11-26',fontsize=13)
for ext in ['png','svg']: fig.savefig(root/f'evidence_overview.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)

fig, axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
levels=g['grouped_exploration']['level']
xx=np.arange(3)
axes[0].bar(xx-.17,[levels[str(i)]['main_accuracy']*100 for i in [3,4,5]],width=.34,color=blue,label='Main correct')
axes[0].bar(xx+.17,[levels[str(i)]['node_weighted_rate']*100 for i in [3,4,5]],width=.34,color=amber,label='Mixed nodes')
axes[0].set(xticks=xx,xticklabels=['Level 3 (42 q)','Level 4 (43 q)','Level 5 (43 q)'],ylim=(0,100),
    ylabel='Percent',title='G2 difficulty strata (exploratory)')
axes[0].legend(fontsize=9)
for mode,color,marker in [('bf16_sdpa',blue,'o'),('bf16_eager',amber,'s'),('fp32_sdpa','#568778','^')]:
    rr=[r for r in a['rows'] if r['mode']==mode]
    axes[1].plot(range(4),[r['full_trimmed_vs_cached_batch']['abs_logp_max'] for r in rr],
        marker=marker,color=color,label=mode.replace('_',' / '))
axes[1].axhline(.1,ls='--',color=grey,label='Provisional max gate = 0.10')
axes[1].set(yscale='log',xticks=range(4),xticklabels=['13','15','16','24'],
    ylabel='Max absolute log-prob difference',xlabel='Fixed action group',title='Full vs cached replay (same precision)')
axes[1].legend(loc='lower left',fontsize=8)
fig.text(.51,-.13,f'FP32 agreement is internal; stored BF16 behavior still differs.{chr(10)}No FP32 gradient check; formal training remains blocked.',fontsize=9)
for ext in ['png','svg']: fig.savefig(root/f'difficulty_and_numerics.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
print('Wrote evidence_overview and difficulty_and_numerics (PNG/SVG).')
