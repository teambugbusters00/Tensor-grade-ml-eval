"""Train and record actual CPU experiments: PPO vs REINFORCE and UCI Optdigits."""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from experiment_download import checked_bytes

ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "experiment_protocol.json"
OBS_SCALE = np.array([2.4, 2.0, 0.2095, 2.0])

def feature(obs):
    return np.clip(np.asarray(obs, dtype=np.float64) / OBS_SCALE, -5, 5)

class Network:
    """Single-output tanh MLP with explicit analytic gradients and Adam."""
    def __init__(self, rng, width, scale=0.1):
        self.params = [rng.normal(0, 0.2, (4,width)), np.zeros(width),
                       rng.normal(0, scale, width), np.array(0.)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        w,b,v,c = self.params
        hidden = np.tanh(x@w+b)
        return hidden@v+c, hidden

    def update(self, x, d_out, lr):
        _, h = self.forward(x)
        _,_,v,_ = self.params
        d_out = np.asarray(d_out)/len(x)
        dh = d_out[:,None]*v*(1-h*h)
        grads = [x.T@dh, dh.sum(axis=0), h.T@d_out, d_out.sum()]
        self.t += 1
        # Global gradient clipping protects small MLPs from exploding updates.
        norm = math.sqrt(sum(float(np.sum(g*g)) for g in grads))
        clip = min(1.0, 0.5/max(norm,1e-12))
        for i,(param,g) in enumerate(zip(self.params,grads)):
            g = g*clip
            self.m[i] = 0.9*self.m[i]+0.1*g
            self.v[i] = 0.999*self.v[i]+0.001*g*g
            m = self.m[i]/(1-0.9**self.t)
            vhat = self.v[i]/(1-0.999**self.t)
            param[...] -= lr*m/(np.sqrt(vhat)+1e-8)
    def export(self):
        return [p.tolist() for p in self.params]

def sigmoid(x):
    return 1 / (1+np.exp(-np.clip(x,-40,40)))

def standardize(x):
    x=np.asarray(x)
    return (x-x.mean())/(x.std()+1e-8)

def actor_step(actor, xs, actions, advantage, lr, entropy, old_prob=None, clip=0.2):
    logits,_=actor.forward(xs)
    p=sigmoid(logits)
    selected=np.where(actions==1,p,1-p)
    if old_prob is None:
        derivative=-advantage*(actions-p)
    else:
        # Exact derivative of clipped policy objective for Bernoulli actions.
        ratio=selected/np.maximum(old_prob,1e-12)
        active=~(((advantage>0)&(ratio>1+clip))|((advantage<0)&(ratio<1-clip)))
        derivative=-advantage*ratio*active*(actions-p)
    derivative+=entropy*logits*p*(1-p)
    actor.update(xs,derivative,lr)

def returns_to_go(rewards, gamma):
    result=np.zeros(len(rewards)); g=0.0
    for i in range(len(rewards)-1,-1,-1):
        g=rewards[i]+gamma*g
        result[i]=g
    return result

def evaluate_rl(gym, actor, seed, n):
    env=gym.make("CartPole-v1")
    seeds=[8_000_000 + seed*100 + i for i in range(n)]
    returns=[]
    for es in seeds:
        obs,_=env.reset(seed=es)
        total=0
        while True:
            z,_=actor.forward(feature(obs))
            obs,reward,terminated,truncated,_=env.step(int(z>=0))
            total+=float(reward)
            if terminated or truncated:
                break
        returns.append(total)
    env.close()
    return seeds, returns

def train_rl(gym, cfg, algorithm, seed, stage):
    env=gym.make(cfg["environment"])
    init=np.random.default_rng(seed)
    actions_rng=np.random.default_rng(seed+10_000)
    shuffle_rng=np.random.default_rng(seed+20_000)
    actor=Network(init,cfg["hidden"])
    critic=Network(init,cfg["hidden"])
    start=time.perf_counter()
    obs,_=env.reset(seed=seed*1000)
    episode=0; running_return=0.0; ep_returns=[]; log=[]
    reinforce_complete=[]; reinforce_partial=[]
    dropped=0; used=0
    for offset in range(0,cfg["steps"],cfg["rollout"]):
        batch=[]
        for _ in range(min(cfg["rollout"],cfg["steps"]-offset)):
            x=feature(obs)
            p=float(sigmoid(actor.forward(x)[0]))
            action=int(actions_rng.random()<p)
            nxt,r,terminated,truncated,_=env.step(action)
            done=terminated or truncated
            running_return+=float(r)
            if algorithm=="PPO":
                value=float(critic.forward(x)[0])
                v_next=0.0 if terminated else float(critic.forward(feature(nxt))[0])
                batch.append((x, action, float(r), p if action else 1-p, value, v_next, done))
            else:
                reinforce_partial.append((x,action,float(r)))
                if done:
                    reinforce_complete.extend(
                        (item[0],item[1],ret) for item,ret in zip(reinforce_partial,returns_to_go([s[2] for s in reinforce_partial],cfg["gamma"]))
                    )
                    reinforce_partial=[]
            obs=nxt
            if done:
                ep_returns.append(running_return)
                running_return=0.0; episode+=1
                obs,_=env.reset(seed=seed*1000+episode)
        if algorithm=="PPO":
            xs=np.stack([b[0] for b in batch]); aa=np.array([b[1] for b in batch])
            rr=np.array([b[2] for b in batch]); old=np.array([b[3] for b in batch])
            vals=np.array([b[4] for b in batch]); nextvals=np.array([b[5] for b in batch])
            ends=np.array([b[6] for b in batch])
            deltas=rr+cfg["gamma"]*nextvals-vals
            gae=np.zeros(len(batch)); adv=0.
            for j in range(len(batch)-1,-1,-1):
                adv=deltas[j]+cfg["gamma"]*cfg["gae_lambda"]*(not ends[j])*adv
                gae[j]=adv
            target=gae+vals; advantages=standardize(gae)
            # Critic target remains fixed across PPO minibatch epochsper frozen rollout.
            for _ in range(cfg["ppo_epochs"]):
                order=shuffle_rng.permutation(len(xs))
                for j in range(0,len(xs),cfg["minibatch"]):
                    k=order[j:j+cfg["minibatch"]]
                    actor_step(actor,xs[k],aa[k],advantages[k],cfg["actor_lr"],
                               cfg["entropy_coefficient"],old[k],cfg["ppo_clip"])
                    critic.update(xs[k],critic.forward(xs[k])[0]-target[k],cfg["critic_lr"])
            used+=len(batch)
        else:
            # Use only complete reward-to-go episodes, never bootstrap REINFORCE.
            # All steps count toward equal interaction budget, partial final episode is reported.
            if len(reinforce_complete)>=cfg["reinforce_batch"] or offset+cfg["rollout"]>=cfg["steps"]:
                if reinforce_complete:
                    xs=np.stack([b[0] for b in reinforce_complete])
                    aa=np.array([b[1] for b in reinforce_complete])
                    advantage=standardize([b[2] for b in reinforce_complete])
                    actor_step(actor,xs,aa,advantage,cfg["actor_lr"],cfg["entropy_coefficient"])
                    used+=len(reinforce_complete); reinforce_complete=[]
        log.append({"steps":min(offset+cfg["rollout"],cfg["steps"]),"completed_episodes":episode,
                    "mean_last_10_returns":float(np.mean(ep_returns[-10:])) if ep_returns else None,
                    "actor_updates":actor.t,"critic_updates":critic.t if algorithm=="PPO" else 0})
    dropped=len(reinforce_partial) if algorithm=="REINFORCE" else 0
    elapsed=time.perf_counter()-start
    env.close()
    eval_seeds,evaluation=evaluate_rl(gym,actor,seed,cfg["evaluation_episode_count"])
    return {
        "algorithm":algorithm,"seed":seed,"stage":stage,"metric":float(np.mean(evaluation)),
        "training_seconds":elapsed,"environment_steps":cfg["steps"],"transitions_used_for_updates":used,
        "dropped_partial_transitions":dropped,"train_episode_returns":ep_returns,
        "eval_episode_seeds":eval_seeds,"eval_episode_returns":evaluation,"training_log":log,
        "actor_checkpoint":actor.export(),
        "critic_checkpoint":critic.export() if algorithm=="PPO" else None
    }

def read_dataset(data, name):
    raw=checked_bytes((data/name).read_bytes(),name)
    arr=np.loadtxt(data/name,delimiter=",",dtype=np.int64)
    if arr.ndim!=2 or arr.shape[1]!=65 or np.min(arr[:,:64])<0 or np.max(arr[:,:64])>16:
        raise ValueError(f"unexpected UCI dataset format {name}")
    if len(raw.splitlines())!=len(arr):
        raise ValueError("split mismatch")
    return arr[:,:64].astype(np.float64)/16, arr[:,64]

def train_digits(x,y,xe,ye,cfg,lr,seed,stage):
    # Paired same initial seed, same samples and order. Only learning rate changes.
    rng=np.random.default_rng(seed+50_000)
    clf=MLPClassifier(hidden_layer_sizes=(cfg["hidden"],),activation="relu",solver="adam",
                      learning_rate_init=lr,batch_size=64,alpha=0.0001,shuffle=False,random_state=seed)
    logs=[]
    start=time.perf_counter()
    for epoch in range(cfg["epochs"]):
        order=rng.permutation(len(x))
        clf.partial_fit(x[order],y[order],classes=np.arange(10))
        logs.append({"epoch":epoch+1,"loss":float(clf.loss_),"training_accuracy":float(clf.score(x,y))})
    elapsed=time.perf_counter()-start
    result=clf.predict(xe)
    ck_hash=hashlib.sha256()
    for arr in clf.coefs_+clf.intercepts_:
        ck_hash.update(np.asarray(arr,dtype="<f8").tobytes(order="C"))
    return {
        "algorithm":f"MLP lr={lr:.3f}","seed":seed,"stage":stage,
        "metric":float(100*np.mean(result==ye)),"training_seconds":elapsed,
        "train_examples":len(x),"epochs":cfg["epochs"],"evaluation_examples":len(xe),
        "training_log":logs,"evaluation_correct":(result==ye).astype(int).tolist(),
        "predictions":result.astype(int).tolist(),"checkpoint_sha256_le_float64":ck_hash.hexdigest(),
        "checkpoint": {"coefs":[a.tolist() for a in clf.coefs_],"intercepts":[a.tolist() for a in clf.intercepts_]}
            if seed==cfg["confirmation_seeds"][0] else None
    }

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--gym-path",type=Path)
    p.add_argument("--out",type=Path,default=ROOT/"experiment_raw.json")
    args=p.parse_args()
    if args.gym_path:
        sys.path.append(str(args.gym_path.resolve()))
    import gymnasium as gym
    protocol=json.loads(PROTOCOL_PATH.read_text())
    if gym.__version__!=protocol["rl"]["gymnasium"]:
        raise ValueError("Unexpected Gymnasium version")
    raw={"protocol":protocol,"protocol_sha256":hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest(),
         "provenance":{"python":sys.version.split()[0],"numpy":np.__version__,"scipy":scipy.__version__,
                       "scikit_learn":sklearn.__version__,"gymnasium":gym.__version__,
                       "platform":platform.platform(),"cpu_count":os.cpu_count(),
                       "threads":{"OPENBLAS_NUM_THREADS":os.getenv("OPENBLAS_NUM_THREADS"),"OMP_NUM_THREADS":os.getenv("OMP_NUM_THREADS")},
                       "dataset":"UCI official Optdigits train/test (CC BY 4.0)","dataset_url":"https://doi.org/10.24432/C50P49",
                       "gym_docs":"https://gymnasium.farama.org/environments/classic_control/cart_pole/"},
         "rl_runs":[],"digits_runs":[]}
    xd,yd=read_dataset(args.data,"optdigits.tra")
    xt,yt=read_dataset(args.data,"optdigits.tes")
    cfg=protocol["digits"]
    x,xv,y,yv=train_test_split(xd,yd,test_size=cfg["validation_fraction"],stratify=yd,random_state=cfg["split_seed"])
    assert len(x)==cfg["train_examples_per_epoch"]
    raw["provenance"]["digit_splits"]={"official_train":len(xd),"development_train":len(x),"validation":len(xv),"official_test":len(xt)}
    def save():
        args.out.write_text(json.dumps(raw,allow_nan=False,separators=(",",":"))+"\n")
    # Discovery stage precedes all confirmation runs, and no protocol changes are made.
    for stage in ("discovery","confirmation"):
        for seed in protocol["rl"][stage+"_seeds"]:
            for algorithm in ("REINFORCE","PPO"):
                result=train_rl(gym,protocol["rl"],algorithm,seed,stage)
                raw["rl_runs"].append(result); save()
                print("RL",stage,seed,algorithm,round(result["metric"],3),round(result["training_seconds"],2),flush=True)
        for seed in cfg[stage+"_seeds"]:
            for lr in (cfg["baseline_lr"],cfg["candidate_lr"]):
                xe,ye=(xv,yv) if stage=="discovery" else (xt,yt)
                result=train_digits(x,y,xe,ye,cfg,lr,seed,stage)
                raw["digits_runs"].append(result); save()
                print("DIGITS",stage,seed,result["algorithm"],round(result["metric"],3),round(result["training_seconds"],2),flush=True)
    raw["completed_at"]=datetime.now(timezone.utc).isoformat()
    save()

if __name__ == "__main__":
    main()
