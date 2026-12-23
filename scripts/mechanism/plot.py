"""Plot the final measured mechanism comparisons."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path('results/mechanism');out=root/'figures';out.mkdir(exist_ok=True)
a=json.loads((root/'analysis.json').read_text());s=json.loads((root/'stage1.json').read_text());f=json.loads((root/'confirmed_feature_swap.json').read_text())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})

def dots(ax,values,labels,title,xlabel):
    means=np.array([v['mean'] for v in values]);low=np.array([v.get('lower',v.get('ci95',[0,0])[0]) for v in values]);high=np.array([v.get('upper',v.get('ci95',[0,0])[1]) for v in values]);y=np.arange(len(values))
    ax.errorbar(means,y,xerr=np.stack([means-low,high-means]),fmt='o',capsize=3,color='#176b91');ax.set_yticks(y,labels);ax.invert_yaxis();ax.axvline(0,color='0.6',lw=1);ax.set_title(title);ax.set_xlabel(xlabel);ax.grid(axis='x',alpha=.2)

fig,axes=plt.subplots(1,2,figsize=(11,4.2))
fields=['target_mode_drift','prediction_mode_drift','readout_mode_drift']
dots(axes[0],[s['intervals']['None'][k] for k in fields],['True Gram','Frozen prediction','NLL covariance'],'Original data: early-to-late mode change','Squared sine of leading-mode angle')
dots(axes[1],[f['intervals']['None'][k] for k in ['control_contribution','readout_contribution','total_error_change']],['Control input change','Readout input change','Net error change'],'New data: fixed-predictor input swap','Contribution to late leading-mode error')
fig.suptitle('Target movement and predictor input effects');fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(out/f'transfer_failure.{ext}')
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,5))
fields=['fixed_adam_direction_effect','fixed_adam_model_effect','fixed_sgd_direction_effect','fixed_sgd_model_effect','fixed_random0_drift','fixed_random1_drift']
labels=['AdamW: change direction','AdamW: change model','SGD: change direction','SGD: change model','Random direction 1: change model','Random direction 2: change model']
for ax,scope,title in zip(axes,['None','24'],['All depths','Held-out depth 24']):dots(ax,[a['intervals']['confirmation'][scope][k] for k in fields],labels,title,'Leading-mode distance; fixed early Fisher metric')
fig.suptitle('Physical interventions on new checkpoint pairs');fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(out/f'direction_model_effects.{ext}')
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
fields=['1_adam_scalar_minus_vector','1_adam_position_minus_vector','representation_drift_mse_improvement','direction_drift_mse_improvement','interaction_drift_mse_improvement']
labels=['Vector vs scalar: mode error','Vector vs position: mode error','Representation: drift squared error','Direction: drift squared error','Interaction: drift squared error']
for ax,scope,title in zip(axes,['None','24'],['All depths','Held-out depth 24']):dots(ax,[a['intervals']['confirmation'][scope][k] for k in fields],labels,title,'Baseline error minus candidate error')
fig.suptitle('New held-out prediction tests: positive values favor the candidate');fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(out/f'held_out_explanations.{ext}')
plt.close(fig)
(out/'scope.json').write_text(json.dumps({'intervals':'2000 paired hierarchical seed/document bootstrap replicates. Only three seeds.','stage1':'Exploratory prior test data.','other_panels':'New confirmation checkpoints and unused articles. No new predictor selection.','prediction_plot':'Mode error and squared drift error are different dimensionless losses; compare signs and intervals within each row, not magnitudes across loss types.'},indent=2)+'\n')
print(str(out))
