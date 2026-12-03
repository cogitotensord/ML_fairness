# Python cell export of Algorithmic Fairness Demo.ipynb
# Open in VS Code and use Run Cell / Run All for visual output.

# %% [markdown]
# # Can an Algorithm Be Fair?
# ## A fictional lending demonstration
# Run **Kernel → Restart Kernel and Run All Cells** in Jupyter Notebook, JupyterLab, or VS Code. Requires Python 3 and a Jupyter kernel; no downloaded dataset or additional numerical packages are needed. Optional sliders require `ipywidgets` (`%pip install ipywidgets`, then restart and run again).
# 
# **Presentation route:** show the applicant chart, compare the policy table, move the thresholds, then ask which trade-off the audience would accept. This demonstration supports the lending portion of the project; it contains no COMPAS data.
# 
# All applicants, groups, and outcomes are synthetic. Group A and Group B represent no real populations. Different outcome distributions are deliberately constructed to expose trade-offs; they do not imply inherent group differences. We assume potential repayment is known even for denied applicants. Real lenders cannot directly observe that counterfactual outcome.

# %%
import math
import random
from html import escape
from IPython.display import display, HTML, SVG

SEED = 1105
def sigmoid(z):
    return 1 / (1 + math.exp(-max(-40, min(40, z))))

def make_applicants(n_per_group, seed):
    rng = random.Random(seed)
    rows = []
    for group, shift in [('A', 0.65), ('B', -0.65)]:
        for _ in range(n_per_group):
            # Shared repayment mechanism; deliberately different feature distributions.
            income = max(15, min(160, rng.gauss(65 + 18*shift, 20)))
            debt = max(0.02, min(0.8, rng.gauss(0.32 - 0.08*shift, 0.12)))
            history = max(0, min(1, rng.gauss(0.72 + 0.12*shift, 0.16)))
            stability = max(0, min(10, rng.gauss(4.5 + shift, 2)))
            x = [(income-65)/20, (debt-0.32)/0.12,
                 (history-0.72)/0.16, (stability-4.5)/2]
            probability = sigmoid(0.5 + 0.65*x[0] - 0.7*x[1] + 0.8*x[2] + 0.3*x[3])
            rows.append(dict(group=group, income=income, debt=debt,
                             history=history, stability=stability, x=x,
                             repays=int(rng.random() < probability)))
    rng.shuffle(rows)
    return rows

train = make_applicants(700, SEED)
validation = make_applicants(350, SEED+1)
test = make_applicants(350, SEED+2)
print('Training:', len(train), '| Validation:', len(validation), '| Test:', len(test))

# %% [markdown]
# ### 1. Train a classifier
# This is logistic regression fitted with gradient descent. Inputs are income, debt-to-income ratio, repayment history, and employment stability. Group membership is **excluded from model training** but retained for auditing and group-specific decision policies. Features correlated with group can still produce disparities.
# 
# Training data fit the model; validation data choose thresholds; the held-out test data evaluate them. During live exploration, repeatedly adjusting thresholds against the test charts turns that test set into exploratory data—not an independent final evaluation.

# %%
weights = [0.0] * 5
for step in range(450):
    gradient = [0.0] * 5
    for row in train:
        features = [1.0] + row['x']
        residual = sigmoid(sum(w*v for w,v in zip(weights, features))) - row['repays']
        for j, value in enumerate(features):
            gradient[j] += residual * value
    for j in range(5):
        weights[j] -= 0.12 * (gradient[j]/len(train) + (0.002*weights[j] if j else 0))

for dataset in (train, validation, test):
    for row in dataset:
        row['score'] = sigmoid(sum(w*v for w,v in zip(weights, [1.0]+row['x'])))
print('Fitted weights:', [round(w, 3) for w in weights])
print('Scores estimate repayment probability; approval is a separate threshold decision.')

# %% [markdown]
# ### 2. Define what we measure
# “Positive” means loan approval. True positives are approvals of applicants who would repay; false positives are approvals of applicants who would default. False negatives are denials of applicants who would repay.
# 
# * **Demographic parity:** equal approval rates.
# * **Equal opportunity:** equal true-positive rates (TPR), or equivalently equal false-negative rates (FNR).
# * **Equalized odds:** equal TPR and false-positive rates (FPR).
# * **Predictive parity:** equal repayment rates among approved applicants (PPV).
# * **Calibration:** at a given score, observed repayment frequency matches that score within each group. It concerns scores, not approval thresholds.
# 
# These are comparisons with different denominators. `—` means a rate is undefined, not zero.

# %%
def divide(a, b):
    return a/b if b else None

def metrics(rows, threshold):
    tp = sum(r['score'] >= threshold and r['repays'] == 1 for r in rows)
    fp = sum(r['score'] >= threshold and r['repays'] == 0 for r in rows)
    fn = sum(r['score'] < threshold and r['repays'] == 1 for r in rows)
    tn = sum(r['score'] < threshold and r['repays'] == 0 for r in rows)
    return dict(n=len(rows), tp=tp, fp=fp, fn=fn, tn=tn,
                base=divide(tp+fn,len(rows)), approval=divide(tp+fp,len(rows)),
                tpr=divide(tp,tp+fn), fpr=divide(fp,fp+tn), fnr=divide(fn,tp+fn),
                ppv=divide(tp,tp+fp), accuracy=divide(tp+tn,len(rows)))

def group_metrics(rows, a, b):
    return {g: metrics([r for r in rows if r['group']==g], t)
            for g,t in [('A',a),('B',b)]}

def pct(x): return '—' if x is None else f'{100*x:.1f}%'
def table(headers, rows):
    head = ''.join(f'<th>{escape(str(h))}</th>' for h in headers)
    body = ''.join('<tr>'+''.join(f'<td>{escape(str(v))}</td>' for v in row)+'</tr>' for row in rows)
    display(HTML('<style>th,td {padding:7px 10px;text-align:right} th {background:#e8eef5;color:#172b4d}</style>'
                 +'<table><tr>'+head+'</tr>'+body+'</table>'))

def dashboard(a=0.5, b=0.5):
    result = group_metrics(test,a,b)
    keys = ['base','approval','tpr','fpr','fnr','ppv','accuracy']
    table(['Group','Threshold','Repayment rate','Approval','TPR','FPR','FNR','PPV','Accuracy'],
          [[g, f'{t:.2f}']+[pct(result[g][k]) for k in keys] for g,t in [('A',a),('B',b)]])
    table(['Group','Approved / repay','Approved / default','Denied / repay','Denied / default'],
          [[g]+[result[g][k] for k in ['tp','fp','fn','tn']] for g in ['A','B']])
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="330" viewBox="0 0 900 330">',
             '<rect width="900" height="330" fill="#fff"/>',
             '<text x="70" y="23" font-size="16">Held-out applicants: blue = would repay; orange = would default</text>']
    for index,(g,t) in enumerate([('A',a),('B',b)]):
        top = 45+index*125
        parts.append(f'<rect x="{70+760*t}" y="{top}" width="{760*(1-t)}" height="95" fill="#e6f3e9"/>')
        parts.append(f'<text x="5" y="{top+45}" fill="#222">Group {g}</text>')
        rng = random.Random(SEED+index)
        for r in [r for r in test if r['group']==g]:
            x = 70+760*r['score']; y = top+8+79*rng.random()
            color = '#2266b0' if r['repays'] else '#c65c00'
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}" opacity="0.65"/>')
        parts.append(f'<line x1="{70+760*t}" x2="{70+760*t}" y1="{top}" y2="{top+95}" stroke="#172b4d" stroke-width="2"/>')
    for tick in [0,.25,.5,.75,1]:
        parts.append(f'<text x="{70+760*tick}" y="305" fill="#222">{tick:.2f}</text>')
    parts.append('<text x="290" y="327" fill="#222">Predicted repayment probability · green region = approval</text></svg>')
    display(SVG(''.join(parts)))
    return result

baseline = dashboard()

# %% [markdown]
# ### 3. Compare policies chosen on validation data
# We search a fixed grid of thresholds. “Approximate parity” policies minimize validation disparity **subject to each group's approval rate staying between 10% and 90%**, then break ties by accuracy. This restriction avoids the trivial approve-everyone or deny-everyone policies. The best grid candidate can still have residual disparity; held-out results can differ further.
# 
# The equalized-odds row minimizes the sum of absolute TPR and FPR gaps. Two deterministic thresholds need not achieve exact equalized odds; randomized post-processing can offer additional operating points. This search is a teaching tool, not an optimal fairness algorithm.

# %%
grid = [i/100 for i in range(5,96)]
cache = {g: {t: metrics([r for r in validation if r['group']==g],t) for t in grid} for g in ['A','B']}
def overall_accuracy(m):
    return sum(v['tp']+v['tn'] for v in m.values())/sum(v['n'] for v in m.values())
def gap(m,key):
    a,b = m['A'][key],m['B'][key]
    return abs(a-b) if a is not None and b is not None else float('inf')

policies = {'Common threshold 0.50': (0.5,0.5)}
best_common = max(grid,key=lambda t: overall_accuracy({g:cache[g][t] for g in ['A','B']}))
policies['Best validation accuracy (common)'] = (best_common,best_common)
for name, criteria in [('Approx. demographic parity',['approval']),
                       ('Approx. equal opportunity',['tpr']),
                       ('Approx. equalized odds',['tpr','fpr'])]:
    candidates = []
    for a in grid:
        for b in grid:
            m = {'A':cache['A'][a], 'B':cache['B'][b]}
            if all(0.10 <= v['approval'] <= 0.90 for v in m.values()):
                candidates.append((sum(gap(m,k) for k in criteria),-overall_accuracy(m),a,b))
    _,_,a,b = min(candidates)
    policies[name] = (a,b)

comparison = []
for name,(a,b) in policies.items():
    m = group_metrics(test,a,b)
    comparison.append([name,f'{a:.2f} / {b:.2f}',pct(overall_accuracy(m))]+
                      [pct(gap(m,k)) for k in ['approval','tpr','fpr','ppv']])
table(['Policy','Threshold A / B','Test accuracy','Approval gap','TPR gap','FPR gap','PPV gap'],comparison)
print('Gaps are absolute differences, displayed in percentage points. No policy is declared morally best.')

# %% [markdown]
# ### 4. Live demonstration
# 1. Start with the same threshold for both groups. Does equal treatment produce equal results?
# 2. Select each validation policy and compare the approval and error rates.
# 3. Move one slider. Who gains access, and which mistakes increase?
# 4. Ask whether accuracy, opportunity, or error exposure should receive priority.
# 
# If widgets are unavailable, edit `THRESHOLD_A` and `THRESHOLD_B` below and rerun this cell. Exact parity is not promised on a finite held-out sample.

# %%
THRESHOLD_A = 0.50
THRESHOLD_B = 0.50
try:
    import ipywidgets as widgets
except ImportError:
    print('Optional ipywidgets is unavailable. Edit the two threshold values and rerun this cell.')
    live_metrics = dashboard(THRESHOLD_A,THRESHOLD_B)
else:
    slider_a = widgets.FloatSlider(value=THRESHOLD_A,min=0,max=1.01,step=.01,
                                   description='Group A',continuous_update=False)
    slider_b = widgets.FloatSlider(value=THRESHOLD_B,min=0,max=1.01,step=.01,
                                   description='Group B',continuous_update=False)
    picker = widgets.Dropdown(options=list(policies),description='Preset')
    output = widgets.Output()
    def refresh(change=None):
        with output:
            output.clear_output(wait=True)
            dashboard(slider_a.value,slider_b.value)
    def choose(change):
        slider_a.value,slider_b.value = policies[change['new']]
    picker.observe(choose,names='value')
    slider_a.observe(refresh,names='value')
    slider_b.observe(refresh,names='value')
    display(widgets.VBox([picker,slider_a,slider_b,output]))
    refresh()

# %% [markdown]
# ### 5. Calibration is a separate question
# Threshold changes do not alter the model's scores, so they do not change its calibration on this fixed population. This table compares average predicted repayment with observed repayment in broad score bins. Small bins are noisy; bin averages can hide differences within bins. Training logistic regression does **not** guarantee held-out calibration. This is a diagnostic, not a claim of exact calibration.

# %%
calibration = []
for group in ['A','B']:
    for low,high in [(0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,1.00001)]:
        rows = [r for r in test if r['group']==group and low <= r['score'] < high]
        calibration.append([group,f'{low:.1f}–{min(high,1):.1f}',len(rows),
                            pct(divide(sum(r['score'] for r in rows),len(rows))),
                            pct(divide(sum(r['repays'] for r in rows),len(rows)))])
table(['Group','Score band','Applicants','Mean prediction','Observed repayment'],calibration)

# %% [markdown]
# ### 6. Reproduce the script's hand-built example
# This separate example exactly matches the narration. It is **not** an output of the trained model. It shows that equalized odds can coexist with unequal approval rates and predictive values.

# %%
script_counts = {'A':dict(tp=60,fp=5,fn=20,tn=15),
                 'B':dict(tp=30,fp=15,fn=10,tn=45)}
script_rows = []
for group,c in script_counts.items():
    tp,fp,fn,tn = [c[k] for k in ['tp','fp','fn','tn']]
    script_rows.append([group,pct((tp+fp)/100),pct(tp/(tp+fn)),
                        pct(fp/(fp+tn)),pct(tp/(tp+fp))])
table(['Group','Approval','TPR','FPR','PPV'],script_rows)

# %% [markdown]
# ### 7. What does this establish?
# The synthetic experiment illustrates trade-offs; it does not prove an impossibility theorem or determine the right moral policy. Chouldechova's predictive-parity/error-balance result and Kleinberg et al.'s score-calibration/class-balance result are distinct theorems with specific assumptions and exceptional cases. Do not equate score calibration with PPV parity after thresholding.
# 
# **Discussion:** A Rawlsian evaluation considers fair opportunity and the least advantaged within the broader institutional system. Harsanyi asks about expected average welfare, including the magnitude and probability of harms. Neither theory mechanically chooses one row of the table. Accuracy is not utility, and a group label alone does not identify the least advantaged.
# 
# ### Sources and provenance
# This notebook adapts the project's **Detailed Project Outline**, especially §§2–6, and the source-note definitions. Data, code, threshold search, and graphics are original illustrative material.
# 
# * Hardt, Price, & Srebro (2016), [Equality of Opportunity in Supervised Learning](https://arxiv.org/abs/1610.02413): equal opportunity, equalized odds, and post-processing.
# * Chouldechova (2017), [Fair Prediction with Disparate Impact](https://doi.org/10.1089/big.2016.0047): predictive parity and error-rate balance.
# * Kleinberg, Mullainathan, & Raghavan (2017), [Inherent Trade-Offs in the Fair Determination of Risk Scores](https://doi.org/10.4230/LIPIcs.ITCS.2017.43): calibration and class-balance conditions.
# * Binns (2018), *Fairness in Machine Learning: Lessons from Political Philosophy*: moral interpretation of statistical criteria.
# * Rawls (2001), *Justice as Fairness: A Restatement*; Harsanyi (1975), *Can the Maximin Principle Serve as a Basis for Morality?*: contrasting philosophical approaches. See the project's source notes for summaries and cautions.
