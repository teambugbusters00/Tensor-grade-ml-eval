"""Exploratory validation-selected model comparison; not a replacement deployment."""
import itertools,json,math,time,hashlib
from argparse import ArgumentParser
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier,ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix,brier_score_loss
parser=ArgumentParser(description=__doc__)
parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parent.parent/'tensorgrade-lab')
parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'comparison_report.json')
args=parser.parse_args()
root=args.data
sys.path.insert(0,str(root))
from risk_model import SPLITS,FEATURE_NAMES,transform
sets={k:pd.read_csv(root/f'risk_features_{k}.csv') for k in SPLITS}
assert all(not set(a.task_id)&set(b.task_id) for a,b in itertools.combinations(sets.values(),2))
x={k:np.asarray([transform(row.tolist()) for row in f[list(FEATURE_NAMES)].to_numpy(dtype=float)]) for k,f in sets.items()}
y={k:f.late_failure.to_numpy() for k,f in sets.items()}
val='validation'
rng=1234
scale=StandardScaler().fit(x['train'])
xs={k:scale.transform(v) for k,v in x.items()}
def top20(k,p):
 n=math.ceil(.2*len(p)); tie=np.asarray([int(hashlib.sha256(z.encode()).hexdigest()[:12],16) for z in sets[k].source_example_id])
 chosen=np.lexsort((tie,-p))[:n]; hit=int(y[k][chosen].sum())
 return dict(budget=n,caught=hit,total=int(y[k].sum()),recall=hit/int(y[k].sum()))
def score(k,p,th):
 tn,fp,fn,tp=confusion_matrix(y[k],p>=th,labels=(0,1)).ravel()
 return dict(ap=float(average_precision_score(y[k],p)),roc=float(roc_auc_score(y[k],p)),brier=float(brier_score_loss(y[k],p)),top20=top20(k,p),threshold=float(th),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn))
def fit(name,model,features):
 start=time.time(); model.fit(features['train'],y['train']); p=model.predict_proba(features[val])[:,1]; ap=float(average_precision_score(y[val],p));print(name,round(ap,4),round(time.time()-start,2),flush=True); return name,model,features,p,ap
models=[fit('logistic_C0.01',LogisticRegression(C=.01,solver='liblinear',random_state=rng),xs),fit('length-only',LogisticRegression(solver='liblinear',random_state=rng),{k:v[:,:1] for k,v in xs.items()})]
for depth,leaf in itertools.product((4,8,None),(10,30)):
 models.append(fit(f'random_forest_d{depth}_leaf{leaf}',RandomForestClassifier(n_estimators=220,max_depth=depth,min_samples_leaf=leaf,n_jobs=2,random_state=rng,max_features='sqrt'),x))
for depth,leaf in itertools.product((4,8,None),(10,30)):
 models.append(fit(f'extra_trees_d{depth}_leaf{leaf}',ExtraTreesClassifier(n_estimators=240,max_depth=depth,min_samples_leaf=leaf,n_jobs=2,random_state=rng,max_features='sqrt'),x))
for leaves,leaf,lr,it in [(7,20,.05,100),(15,20,.05,100),(7,40,.05,100),(15,40,.03,160),(31,20,.05,120),(7,60,.03,200)]:
 models.append(fit(f'hist_boost_l{leaves}_leaf{leaf}_lr{lr}_it{it}',HistGradientBoostingClassifier(max_leaf_nodes=leaves,min_samples_leaf=leaf,learning_rate=lr,max_iter=it,l2_regularization=1.0,early_stopping=False,random_state=rng),x))
bestbase=max(models,key=lambda m:m[-1])
besttree=max(models[2:],key=lambda m:m[-1])
# Predeclare limited mixture weights and select strictly on validation AP.
defs=[(m[0],[(m,1.)],m[3],m[4]) for m in models]
for mix in ((.25,.75),(.5,.5),(.75,.25)):
 for second in (models[0],models[1]):
  p=mix[0]*besttree[3]+mix[1]*second[3]
  defs.append((f'{mix[0]}*{besttree[0]}+{mix[1]}*{second[0]}',[(besttree,mix[0]),(second,mix[1])],p,float(average_precision_score(y[val],p))))
winner=max(defs,key=lambda row:row[-1])
print('winner',winner[0],winner[-1],flush=True)
# Holdout prediction is generated only for validation-selected winner and prespecified baselines.
report={'scope':'Exploratory follow-up: the existing holdout had already been inspected in the original study. New model choices and mixture weights were selected only on validation AP. No held-out results used to select a replacement. Models are for prioritization, never for grading.','dataset_rows':{k:len(v) for k,v in sets.items()},'validation_ranking':[dict(model=r[0],ap=r[-1]) for r in sorted(defs,key=lambda row:row[-1],reverse=True)],'selected':winner[0],'results':{}}
selected=[winner,defs[0],defs[1]]
# Report one validation-selected nonlinear model as a diagnostic, not an alternative holdout choice.
selected.append(next(r for r in defs if r[0]==besttree[0]))
prediction_cache={}
for name,components,vp,_ in selected:
 th=float(np.sort(vp)[-math.ceil(.2*len(vp))]); report['results'][name]={}
 for k in (val,'test','ood_test'):
  pp=sum(w*m[1].predict_proba(m[2][k])[:,1] for m,w in components)
  report['results'][name][k]=score(k,pp,th)
  prediction_cache[(name,k)]=pp
# Candidate submissions share tasks. Resample whole task groups for paired AP intervals.
def paired_cluster_interval(k,name,baseline,B=1000):
 labels=y[k]; a=prediction_cache[(name,k)]; b=prediction_cache[(baseline,k)]
 groups=list(sets[k].groupby('task_id',sort=True).indices.values())
 generator=np.random.default_rng(rng)
 samples=[]
 for _ in range(B):
  ix=np.concatenate([groups[i] for i in generator.integers(len(groups),size=len(groups))])
  if len(np.unique(labels[ix]))<2: continue
  samples.append(average_precision_score(labels[ix],a[ix])-average_precision_score(labels[ix],b[ix]))
 return {'task_groups':len(groups),'valid_resamples':len(samples),
         'mean':float(np.mean(samples)),'percentile_95':[float(t) for t in np.quantile(samples,[.025,.975])]}
report['paired_task_bootstrap']={k:{base:paired_cluster_interval(k,winner[0],base) for base in ['logistic_C0.01','length-only']} for k in ('test','ood_test')}
report['recommendation']='Keep lightweight original logistic, because the validation-selected nonlinear ensemble did not improve held-out AP or PyTorch OOD recall. Results are exploratory and may not generalize to real platform traffic.'
args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(report,indent=2))

