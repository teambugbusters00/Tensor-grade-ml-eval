"""Reproduce the model with pinned public executions; raw code stays out of the repo."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,confusion_matrix,precision_score,recall_score, fbeta_score

from risk_model import SPLITS,LIBRARIES,FEATURE_NAMES,COUNTS,static_features,transform,predict

REV="1579e4766c7502f0dde6b1ee57d693c7689c8c11"
UPSTREAM_REV="e75ef26fedea7415bdffd3e1cbff95ddad89e7e2"
BASE=f"https://huggingface.co/datasets/Samsoup/DSCodeBench/resolve/{REV}/data/seed_1234/"
OFFICIAL=f"https://raw.githubusercontent.com/ShuyinOuyang/DSCodeBench/{UPSTREAM_REV}/benchmark/DSCodeBench.json"
SHA={
 "train":"e7b2a86b0debaa811d8a4b9b8b81a94ec441f65dace870e1a863f56b9319abf4",
 "validation":"b8a5afab566a8821f6465d828a81a745e86b87b8fcc4974505392c3f0a3a99f9",
 "test":"b707c2a7b93b89c4d8e5318b7c26a778880767429a1299063f58418d937cec96",
 "ood_test":"98cbb764e752468e27ecd10c2ff08f7c9116a7f9553080a604cd0c8c3b45b4d3",
 "official":"5cf59cf14161016b2b50701db3ae77a186d597841e1777c47393ea78f3a6dc4c",
}
LABEL="late_failure"
SEED=1234

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def fetch(dest:Path):
    dest.mkdir(parents=True,exist_ok=True)
    def get(split):
        p=dest/("official-DSCodeBench.json" if split=="official" else split+".parquet")
        url=OFFICIAL if split=="official" else BASE+split+".parquet?download=true"
        if not p.exists():
            with urllib.request.urlopen(url,timeout=180) as r:p.write_bytes(r.read())
        if sha(p)!=SHA[split]:raise ValueError(f"{split} hash mismatch")
        print(f"verified {split}: {p.stat().st_size:,} bytes",flush=True)
    with ThreadPoolExecutor(max_workers=5) as e:list(e.map(get,[*SPLITS,"official"]))

def prepare(data:Path,out:Path):
    # Cross-check source IDs against the actual pinned author-released dataset.
    original={json.loads(line)["problem_id"] for line in (data/"official-DSCodeBench.json").read_text().splitlines() if line.strip()}
    groups={}; info={}
    for split in SPLITS:
        d=pd.read_parquet(data/(split+".parquet"),columns=["example_id","task_id","problem_id","source_commit","library","generated_code","correctness_vector"])
        if d["example_id"].duplicated().any():raise ValueError("duplicate row key")
        if set(d.source_commit)!={UPSTREAM_REV}:raise ValueError("wrong upstream revision")
        if not set(d.problem_id)<=original:raise ValueError("unmatched task ID")
        v=np.stack(d.correctness_vector)
        if v.shape!=(len(d),200) or not np.isin(v,[0,1]).all():raise ValueError("unexpected vector")
        # Only candidates that passed all first three released tests enter the risk cohort.
        # Remaining 197 outcomes are used exclusively for the target label.
        eligible=np.all(v[:,:3]==1,axis=1)
        target=np.any(v[:,3:]==0,axis=1)
        groups[split]=set(d.task_id)
        chosen=d.loc[eligible]
        values=[static_features(c,l) for c,l in zip(chosen.generated_code,chosen.library)]
        df=pd.DataFrame(values,columns=FEATURE_NAMES,dtype="int32")
        df.insert(0,"source_example_id",chosen.example_id.to_list());df.insert(1,"task_id",chosen.task_id.to_list())
        df.insert(2,"library",chosen.library.to_list());df[LABEL]=target[eligible].astype(int)
        # No code/text/test vectors persisted. Identifiers+integer counts+derived binary outcome only.
        df.to_csv(out/f"risk_features_{split}.csv",index=False)
        info[split]={"download_rows":int(len(d)),"unique_tasks":int(d.task_id.nunique()),"first_three_pass":int(eligible.sum()),
                     "late_failures":int((eligible&target).sum()),"cohort_tasks":int(chosen.task_id.nunique()),"libraries":sorted(set(d.library))}
    # Reject any task overlap (different model outputs from the same exercise are correlated).
    for i,a in enumerate(SPLITS):
        for b in SPLITS[i+1:]:
            if groups[a]&groups[b]:raise ValueError("task leakage between partitions")
    print("official source IDs matched",len(set().union(*groups.values())),"/",len(original),flush=True)
    return {"splits":info,"official_problem_ids":len(original),"matched_task_ids":len(set().union(*groups.values()))}

def metrics(y,p,threshold):
    pred=p>=threshold;tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"average_precision":float(average_precision_score(y,p)),"roc_auc":float(roc_auc_score(y,p)),"brier":float(brier_score_loss(y,p)),
            "threshold":float(threshold),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),
            "selected":int(pred.sum()),"tp":int(tp),"fp":int(fp),"fn":int(fn),"tn":int(tn)}

def budget(y,p,ids):
    n=math.ceil(.20*len(y))
    # Stable hashed source IDs break ties without looking at the labels.
    tie=np.array([int(hashlib.sha256(x.encode()).hexdigest()[:12],16) for x in ids])
    order=np.lexsort((tie,-p))[:n]
    hit=int(y[order].sum())
    return {"budget":n,"late_failures_caught":hit,"late_failures_total":int(y.sum()),"precision":hit/n,"recall":hit/int(y.sum())}

def train(out:Path,info):
    frames={s:pd.read_csv(out/f"risk_features_{s}.csv") for s in SPLITS}
    raw={s:frames[s][list(FEATURE_NAMES)].to_numpy(dtype=float) for s in SPLITS}
    features={s:np.array([transform(x.tolist()) for x in raw[s]]) for s in SPLITS}
    y={s:frames[s][LABEL].to_numpy() for s in SPLITS}
    groups={s:set(frames[s].task_id) for s in SPLITS}
    for i,a in enumerate(SPLITS):
        for b in SPLITS[i+1:]:
            assert not groups[a]&groups[b]
    # Fit scaling parameters on train only; transformation is fixed for validation and test.
    scaler=StandardScaler().fit(features["train"])
    scaled={s:scaler.transform(features[s]) for s in SPLITS}
    # Explore only pre-defined L2 regularization strengths, selecting by validation AP.
    candidate_models=[]
    for c in [0.01,0.1,1,10]:
        clf=LogisticRegression(C=c,max_iter=2000,random_state=SEED,solver="liblinear").fit(scaled["train"],y["train"])
        val=clf.predict_proba(scaled["validation"])[:,1]
        candidate_models.append((average_precision_score(y["validation"],val),c,clf))
    # Once selected, no re-fitting on holdout or tuning from test/OOD outcomes.
    score,c,clf=max(candidate_models,key=lambda m:m[0])
    preds={s:clf.predict_proba(scaled[s])[:,1] for s in SPLITS}
    # Fixed threshold picked on validation to flag its highest 20% risk.
    threshold=float(np.sort(preds["validation"])[-math.ceil(.2*len(y["validation"]))])
    # Constant prevalence and train-conditioned smoothed library prior baselines.
    prior=float(y["train"].mean())
    rates=frames["train"].groupby("library")[LABEL].agg(["sum","count"])
    rates=((rates["sum"]+10*prior)/(rates["count"]+10)).to_dict()
    def lib_prob(s):return frames[s].library.map(rates).fillna(prior).to_numpy(dtype=float)
    # Fit a length-only baseline rather than presupposing longer code is riskier.
    length=LogisticRegression(max_iter=1000,solver="liblinear").fit(scaled["train"][:,:1],y["train"])
    result={}
    for s in SPLITS:
        p=preds[s];ids=frames[s].source_example_id.to_list()
        result[s]={"samples":len(p),"late_failures":int(y[s].sum()),"base_rate":float(y[s].mean()),
          "model":metrics(y[s],p,threshold),"model_top20":budget(y[s],p,ids),
          "constant_baseline":{"average_precision":float(y[s].mean()),"roc_auc":0.5,"brier":float(brier_score_loss(y[s],np.full(len(p),prior))),"top20_expected_caught":math.ceil(.2*len(p))*float(y[s].mean())},
          "library_prior_baseline":{"average_precision":float(average_precision_score(y[s],lib_prob(s))),"roc_auc":float(roc_auc_score(y[s],lib_prob(s))),"top20":budget(y[s],lib_prob(s),ids)},
          "length_baseline":{"average_precision":float(average_precision_score(y[s],length.predict_proba(scaled[s][:,:1])[:,1])),"roc_auc":float(roc_auc_score(y[s],length.predict_proba(scaled[s][:,:1])[:,1])),"top20":budget(y[s],length.predict_proba(scaled[s][:,:1])[:,1],ids)}}
    # Export simple numeric parameters to avoid pickle and permit stdlib deployment.
    artifact={"schema_version":"1.0","model":"L2 logistic regression","feature_names":list(FEATURE_NAMES),"mean":scaler.mean_.tolist(),
              "scale":scaler.scale_.tolist(),"coefficients":clf.coef_[0].tolist(),"intercept":float(clf.intercept_[0]),"threshold":threshold,
              "hyperparameter_C":c,"scikit_learn_version":sklearn.__version__}
    # Numerically verify serving inference against the original sklearn model for every sample.
    for s in SPLITS:
        for index in range(len(raw[s])):
            assert abs(predict(raw[s][index].tolist(),artifact)-preds[s][index])<1e-11
    # Fixed descriptive examples (first five test rows by source order; not outcome-picked).
    showcase=[]
    for idx in range(min(5,len(frames["test"]))):
        row=frames["test"].iloc[idx]
        showcase.append({"source_example_id":row.source_example_id,"task_id":row.task_id,"library":row.library,"label":int(row[LABEL]),
                         "feature_values":raw["test"][idx].tolist(),"stored_probability":float(preds["test"][idx])})
    report={"schema_version":"1.0","source_dataset":"Samsoup/DSCodeBench derived execution pack","pack_revision":REV,"official_upstream":"ShuyinOuyang/DSCodeBench","upstream_revision":UPSTREAM_REV,
            "config":"seed_1234","sha256":SHA,"provenance":info,"model":"L2 logistic regression","features":list(FEATURE_NAMES),"threshold_rule":"top 20% risk in validation; threshold applied unchanged to all partitions",
            "validation_hyperparameter_scores":{str(c):float(s) for s,c,_ in candidate_models},"metrics":result,
            "limitations":"Retrospective model-generated candidates, not TensorTonic or human submissions; dataset pack separate from original author dataset; first-three order from released correctness vectors, no new candidate executions; train and validation only used for fitting and selection; model ranks risk and never grants grading acceptance.",
            "showcase_examples":showcase}
    for name,d in [("risk_report.json",report),("risk_weights.json",artifact)]:
        (out/name).write_text(json.dumps(d,indent=2,allow_nan=False))
    print(json.dumps({"chosen_C":c,"validation_threshold":threshold,"test":result["test"],"pytorch_ood":result["ood_test"]},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("../tensorgrade-data-private"))
    p.add_argument("--out",type=Path,default=Path("."))
    p.add_argument("--from-features",action="store_true",help="train from derived CSVs already in output folder, preserving previous source summary")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.from_features: info=json.loads((args.out/"risk_report.json").read_text())["provenance"]
    else:fetch(args.data);info=prepare(args.data,args.out)
    train(args.out,info)
