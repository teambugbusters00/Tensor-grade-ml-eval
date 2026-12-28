"""TensorGrade: deterministic mutation testing for ML challenge authoring."""
from __future__ import annotations

import argparse
import copy
from decimal import Decimal, localcontext
from dataclasses import dataclass
from functools import partial
import json
import math
import random
import statistics
import time
from typing import Callable, Any

Vector = list[float]
Matrix = list[Vector]
EPS = 1e-5
BUDGET = 12
DEV_SEEDS = (7, 19, 31)
EVAL_SEEDS = (101, 137, 199, 241, 307, 389, 443, 503)
TASKS = ("softmax", "layernorm", "masked_attention")
SUITES = ("fixed", "random", "property")
FAMILIES = {
    "softmax": {"naive_exp":"dev", "round_output":"dev", "wrong_axis":"evaluation", "clip_logits":"evaluation", "integer_logits":"evaluation", "drop_small_probability":"evaluation"},
    "layernorm": {"no_epsilon":"dev","global_stats":"dev","sample_variance":"evaluation","epsilon_outside_root":"evaluation","rounded_stats":"evaluation","constant_passthrough":"evaluation"},
    "masked_attention": {"mask_after_softmax":"dev","unscaled":"dev","all_mask_uniform":"evaluation","wrong_mask_polarity":"evaluation","clip_scores":"evaluation","self_attention_only":"evaluation"},
}


def softmax_ref(x: Vector) -> Vector:
    m = max(x)
    shifted = [math.exp(v-m) for v in x]
    total = math.fsum(shifted)
    return [v/total for v in shifted]


def layernorm_ref(x: Matrix) -> Matrix:
    out = []
    for row in x:
        mu = math.fsum(row)/len(row)
        var = math.fsum((a-mu)**2 for a in row)/len(row)
        out.append([(a-mu)/math.sqrt(var+EPS) for a in row])
    return out


def attention_ref(q: Matrix, k: Matrix, v: Matrix, mask: list[list[bool]]) -> Matrix:
    out = []
    for i, query in enumerate(q):
        valid = [j for j in range(len(k)) if mask[i][j]]
        if not valid:
            out.append([0.0] * len(v[0]))
            continue
        p = softmax_ref([math.fsum(a*b for a,b in zip(query,k[j]))/math.sqrt(len(query)) for j in valid])
        out.append([math.fsum(p[t]*v[j][d] for t,j in enumerate(valid)) for d in range(len(v[0]))])
    return out


def softmax_candidate(x: Matrix, variant: str = "reference") -> Matrix:
    if variant == "wrong_axis":
        return [list(r) for r in zip(*(softmax_ref(list(col)) for col in zip(*x)))]
    out = []
    for row in x:
        # Independent stable implementation with regular sum.
        vals = list(row)
        if variant == "clip_logits": vals = [max(-20., min(20., z)) for z in vals]
        if variant == "integer_logits": vals = [float(int(z)) for z in vals]
        offset = 0 if variant == "naive_exp" else max(vals)
        ex = [math.exp(z-offset) for z in vals]
        den = sum(ex)
        result = [a/den for a in ex]
        if variant == "round_output": result = [round(z,3) for z in result]
        if variant == "drop_small_probability": result = [z if z>=1e-4 else 0. for z in result]
        out.append(result)
    return out


def layernorm_candidate(x: Matrix, variant: str = "reference") -> Matrix:
    out = []
    for row in x:
        vals = [v for r in x for v in r] if variant == "global_stats" else row
        mu = sum(vals)/len(vals)
        if variant == "rounded_stats": mu=round(mu, 3)
        residuals = [(v-mu)**2 for v in vals]
        if variant == "sample_variance": var=sum(residuals)/max(1,len(vals)-1)
        else: var=sum(residuals)/len(vals)
        if variant=="constant_passthrough" and var==0: out.append(list(row)); continue
        if variant=="epsilon_outside_root": denom=math.sqrt(var)+EPS
        else: denom=math.sqrt(var+(0. if variant=="no_epsilon" else EPS))
        out.append([(v-mu)/denom for v in row])
    return out


def attention_candidate(q: Matrix,k: Matrix,v:Matrix,mask:list[list[bool]],variant: str="reference") -> Matrix:
    out=[]
    for i,x in enumerate(q):
        scores=[sum(a*b for a,b in zip(x,key))/(1. if variant=="unscaled" else math.sqrt(len(x))) for key in k]
        if variant=="clip_scores": scores=[max(-20.,min(20.,a)) for a in scores]
        valid=[j for j in range(len(k)) if (not mask[i][j] if variant=="wrong_mask_polarity" else mask[i][j])]
        if variant=="self_attention_only": valid=[j for j in valid if j==i]
        if not valid:
            if variant=="all_mask_uniform": out.append([sum(r[d] for r in v)/len(v) for d in range(len(v[0]))])
            else: out.append([0.0]*len(v[0]))
            continue
        if variant=="mask_after_softmax":
            p=softmax_ref(scores)
            out.append([sum(p[j]*v[j][d] for j in valid) for d in range(len(v[0]))])
        else:
            vals=[scores[j] for j in valid]
            terms=[math.exp(a-max(vals)) for a in vals]; p=[a/sum(terms) for a in terms]
            out.append([sum(p[t]*v[j][d] for t,j in enumerate(valid)) for d in range(len(v[0]))])
    return out


def oracle(task:str,args:tuple) -> Matrix:
    if task=="softmax": return [softmax_ref(row) for row in args[0]]
    if task=="layernorm": return layernorm_ref(*args)
    return attention_ref(*args)


def decimal_oracle(task:str,args:tuple)->Matrix:
    """Higher-precision, separate formula implementation used for reference checks."""
    D=lambda x:Decimal(str(x))
    def weights(row):
        # Log normalizer from decimal exponentials; use common offset for extreme inputs.
        terms=[(v-max(row)).exp() for v in row]
        z=sum(terms)
        return [t/z for t in terms]
    with localcontext() as ctx:
        ctx.prec=50
        if task=="softmax":
            return [[float(p) for p in weights([D(x) for x in row])] for row in args[0]]
        if task=="layernorm":
            out=[]
            for row in args[0]:
                n=D(len(row)); nums=[D(v) for v in row]
                mean=sum(nums)/n
                # Second moment formula instead of summing centered squares.
                variance=sum(v*v for v in nums)/n-mean*mean
                denom=(max(variance,Decimal(0))+D(EPS)).sqrt()
                out.append([float((v-mean)/denom) for v in nums])
            return out
        q,k,v,mask=args
        out=[]
        scale=D(len(q[0])).sqrt()
        for query,keep in zip(q,mask):
            valid=[j for j,flag in enumerate(keep) if flag]
            if not valid:out.append([0.]*len(v[0]));continue
            dots=[sum(D(a)*D(b) for a,b in zip(k[j],query))/scale for j in valid]
            probs=weights(dots)
            out.append([float(sum(prob*D(v[j][dim]) for prob,j in zip(probs,valid))) for dim in range(len(v[0]))])
        return out


def candidate(task:str,variant:str) -> Callable:
    funcs={"softmax":softmax_candidate,"layernorm":layernorm_candidate,"masked_attention":attention_candidate}
    return partial(funcs[task],variant=variant)


@dataclass(frozen=True)
class Probe:
    name: str
    args: tuple
    expected: Matrix
    category: str


def make(task:str,name:str,args:tuple,category:str="oracle") -> Probe:
    return Probe(name,args,oracle(task,args),category)


def mat(rng:random.Random,n:int,d:int,scale:float=1.)->Matrix:
    return [[round(rng.uniform(-scale,scale),6) for _ in range(d)] for _ in range(n)]


def random_args(task:str,rng:random.Random) -> tuple:
    # Representative ordinary distribution; non-square, singleton and masks are included.
    if task in ("softmax","layernorm"):
        return (mat(rng,rng.randint(1,4),rng.randint(1,6),rng.choice([.1,1.,4.,10.])),)
    n,m,d,dv=[rng.randint(1,5) for _ in range(4)]
    q,k,v=mat(rng,n,d,3.),mat(rng,m,d,3.),mat(rng,m,dv,3.)
    mask=[[rng.random()>.35 for _ in range(m)] for _ in range(n)]
    return q,k,v,mask


def fixed(task:str)->list[Probe]:
    if task in ("softmax","layernorm"):
        examples=([[-1.,0.,1.],[1.,2.,3.]], [[0.,1.]], [[1.,1.,1.]])
        return [make(task,f"fixed/{i}",(copy.deepcopy(a),)) for i,a in enumerate(examples)]
    examples=[
        ([[0.,1.]], [[1.,0.],[0.,1.]], [[1.,2.],[3.,4.]], [[True,True]]),
        ([[1.,0.]], [[1.,0.],[0.,1.]], [[2.],[4.]], [[True,False]]),
        ([[0.,0.]], [[1.,1.]], [[8.]], [[True]]),
    ]
    return [make(task,f"fixed/{i}",a) for i,a in enumerate(examples)]


def property_probes(task:str,rng:random.Random)->list[Probe]:
    result=[]
    def add(name,args,category="boundary"):result.append(make(task,name,args,category))
    if task=="softmax":
        base=mat(rng,2,5,3.)
        base_expected=oracle(task,(base,))
        shifted=[[v+(1100. if i==0 else -1100.) for v in row] for i,row in enumerate(base)]
        result.append(Probe("shift invariance / extreme offsets",(shifted,),base_expected,"metamorphic"))
        perm=[2,4,0,3,1]
        result.append(Probe("column permutation equivariance",([[row[j] for j in perm] for row in base],),[[row[j] for j in perm] for row in base_expected],"metamorphic"))
        add("large signed logits",([[1000.,999.,-1000.],[-1000.,-1002.,-1005.]],))
        add("non-rectangular dimensions 2 x 1",([[0.125],[-0.25]],))
        add("near tie / fractional logits",([[.125,.126,.127],[1.75,-.51,.333]],))
        add("small but nonzero tail",([[0.,-10.,-11.]],))
    elif task=="layernorm":
        base=mat(rng,2,4,3.)
        shift=[[v+(700. if i==0 else -300.) for v in row] for i,row in enumerate(base)]
        exp=oracle(task,(base,))
        result.append(Probe("row-wise translation invariance",(shift,),exp,"metamorphic"))
        perm=[2,0,3,1]
        result.append(Probe("feature permutation equivariance",([[r[j] for j in perm] for r in base],),[[r[j] for j in perm] for r in exp],"metamorphic"))
        add("epsilon dominates",([[1.,1.00001,1.00002],[-.001,-.001001,-.001002]],))
        add("nonzero constant rows",([[4.,4.,4.],[-3.,-3.,-3.]],))
        add("singleton feature dimension",([[32.],[-7.]],))
        add("mixed scale / unequal row statistics",([[-20.,10.,30.],[.111,.121,.131]],))
    else:
        q,k,v,mask=random_args(task,rng)
        # Make key/value permutation a true metamorphic probe under a matching mask permutation.
        perm=list(reversed(range(len(k))))
        expected=oracle(task,(q,k,v,mask))
        result.append(Probe("key-value permutation equivariance",(q,[k[j] for j in perm],[v[j] for j in perm],[[r[j] for j in perm] for r in mask]),expected,"metamorphic"))
        q,k,v,mask=([[1.,-2.],[2.,1.]],[[1.,1.],[-2.,1.],[1.,-1.]],[[1.,2.],[3.,-4.],[5.,6.]],[[True,False,True],[False,True,True]])
        expected=oracle(task,(q,k,v,mask))
        # Append a huge key/value masked out for every query: no output change.
        result.append(Probe("masked token inertness",(q,k+[[1000.,1000.]],v+[[1e6,-1e6]],[r+[False] for r in mask]),expected,"metamorphic"))
        add("fully masked row and asymmetric shape",(q,k,v,[[False,False,False],[True,True,False]]))
        add("extreme scores / stable normalization",([[1000.,1000.]],[[1.,1.],[1.,.999],[-1.,-1.]],[[1.,3.],[2.,4.],[9.,9.]],[[True,True,True]]))
        add("cross attention no diagonal",([[.1,1.]],[[.2,2.],[.3,-1.]],[[1.],[7.]],[[False,True]]))
        add("query dimension one",([[.3]],[[1.],[-1.]],[[1.],[3.]],[[True,True]]))
    return result


def probes(task:str,suite:str,seed:int,budget:int=BUDGET)->list[Probe]:
    if suite=="fixed":return fixed(task)
    rng=random.Random(seed)
    if suite=="random":return [make(task,f"random/{i}",random_args(task,rng),"random") for i in range(budget)]
    if suite!="property":raise ValueError("unknown suite")
    # Half the same ordinary cases as random baseline, half contract-driven probes.
    random_cases=[make(task,f"random/{i}",random_args(task,rng),"random") for i in range(budget//2)]
    specials=property_probes(task,random.Random(seed+13001))[:budget-len(random_cases)]
    while len(random_cases)+len(specials)<budget:
        i=len(random_cases)+len(specials);random_cases.append(make(task,f"random/{i}",random_args(task,rng),"random"))
    return random_cases+specials


def compare(actual:Any, expected:Matrix)->tuple[bool,str,float|None]:
    if not isinstance(actual,list) or len(actual)!=len(expected):return False,"row shape mismatch",None
    maxerr=0.
    for a,b in zip(actual,expected):
        if not isinstance(a,list) or len(a)!=len(b):return False,"column shape mismatch",None
        for x,y in zip(a,b):
            if not isinstance(x,(float,int)) or not math.isfinite(x):return False,"non-finite output",None
            maxerr=max(maxerr,abs(x-y))
            if not math.isclose(x,y,rel_tol=1e-6,abs_tol=1e-8):
                return False,f"numerical mismatch: got {x:.8g}, expected {y:.8g}",abs(x-y)
    return True,"pass",maxerr


def evaluate(task:str,variant:str,ps:list[Probe],seed:int,suite:str)->dict:
    fn=candidate(task,variant)
    tests=[]
    for p in ps:
        start=time.perf_counter_ns()
        try:
            actual=fn(*copy.deepcopy(p.args))
            ok,reason,err=compare(actual,p.expected)
        except Exception as exc:
            ok,reason,err=False,type(exc).__name__,None
        tests.append({"name":p.name,"category":p.category,"passed":ok,"reason":reason,"error":err,"elapsed_us":round((time.perf_counter_ns()-start)/1000,2)})
    n=sum(t["passed"] for t in tests)
    first=next((dict(t, inputs=pr.args, expected=pr.expected) for t,pr in zip(tests,ps) if not t["passed"]),None)
    return {"task":task,"variant":variant,"suite":suite,"seed":seed,"passed":n,"total":len(tests),"accepted":n==len(tests),"binary_reward":int(n==len(tests)),"shaped_reward":n/len(tests),"first_failure":first,"tests":tests}


def single_task(task:str,seed:int)->dict:
    if task not in TASKS:raise ValueError("invalid task")
    rows=[]
    for variant in ("reference",*FAMILIES[task]):
        scores={s:evaluate(task,variant,probes(task,s,seed),seed,s) for s in SUITES}
        rows.append({"variant":variant,"split":FAMILIES[task].get(variant,"correct"),"scores":scores})
    return {"task":task,"seed":seed,"rows":rows,"budget":BUDGET}


def benchmark(split:str="evaluation")->dict:
    if split not in ("dev","evaluation"):raise ValueError("unknown split")
    seeds=EVAL_SEEDS if split=="evaluation" else DEV_SEEDS
    records=[]
    for seed in seeds:
        for task in TASKS:
            ps={s:probes(task,s,seed) for s in SUITES}
            for variant in ("reference",*(v for v,k in FAMILIES[task].items() if k==split)):
                for suite in SUITES:
                    row=evaluate(task,variant,ps[suite],seed,suite)
                    records.append(row)
    stats={}
    for s in SUITES:
        data=[r for r in records if r["suite"]==s]
        mutants=[r for r in data if r["variant"]!="reference"]
        correct=[r for r in data if r["variant"]=="reference"]
        per_seed=[sum(not r["accepted"] for r in mutants if r["seed"]==seed)/sum(r["seed"]==seed for r in mutants) for seed in seeds]
        stats[s]={"mutant_killed":sum(not r["accepted"] for r in mutants),"mutant_trials":len(mutants),
                  "mutation_score":sum(not r["accepted"] for r in mutants)/len(mutants),
                  "correct_accepted":sum(r["accepted"] for r in correct),"correct_trials":len(correct),
                  "seed_score_range":[min(per_seed),max(per_seed)],
                  "candidate_invocations":sum(r["total"] for r in data),
                  "mean_trial_latency_ms":statistics.mean(sum(t["elapsed_us"] for t in r["tests"])/1000 for r in data)}
    by_task={}
    for task in TASKS:
        by_task[task]={s:{"killed":sum(not r["accepted"] for r in records if r["task"]==task and r["suite"]==s and r["variant"]!="reference"),
                          "trials":sum(r["task"]==task and r["suite"]==s and r["variant"]!="reference" for r in records)} for s in SUITES}
    
    # Compare the same variant family across seeds rather than treating each seed as independent.
    paired=[]
    for task in TASKS:
        for variant,key in FAMILIES[task].items():
            if key!=split:continue
            hits={s:sum(not r["accepted"] for r in records if r["task"]==task and r["variant"]==variant and r["suite"]==s) for s in SUITES}
            paired.append({"task":task,"variant":variant,"seeds":len(seeds),"kills":hits,"paired_delta":(hits["property"]-hits["random"])/len(seeds)})
    # Descriptive family-cluster bootstrap, conditional on this authored set; no broad population inference.
    brng=random.Random(20261228)
    deltas=[x["paired_delta"] for x in paired]
    resamples=sorted(statistics.mean(brng.choices(deltas,k=len(deltas))) for _ in range(2000))
    interval=[resamples[49],resamples[1949]]
    clusters={"count":len(paired),"improved":sum(d>0 for d in deltas),"unchanged":sum(d==0 for d in deltas),"regressed":sum(d<0 for d in deltas),"mean_paired_delta":statistics.mean(deltas),"descriptive_bootstrap_95":interval,"bootstrap_seed":20261228,"bootstrap_draws":2000,"note":"Family-cluster resampling of hand-authored mutant families; descriptive only, not generalization confidence."}
    return {"schema_version":"1.1","split":split,"seeds":list(seeds),"budget":BUDGET,"stats":stats,"by_task":by_task,"family_pairs":paired,"family_cluster_summary":clusters,"records":records}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=["dev","evaluation"],default="evaluation")
    p.add_argument("--output",help="Write full reproducible JSON report")
    p.add_argument("--seed",type=int,help="Inspect an individual seed")
    p.add_argument("--task",choices=TASKS,default="softmax")
    a=p.parse_args()
    data=single_task(a.task,a.seed) if a.seed is not None else benchmark(a.split)
    if a.output:
        with open(a.output,"w",encoding="utf-8") as f:json.dump(data,f,separators=(",",":"),allow_nan=False)
    print(json.dumps(data["stats"] if "stats" in data else data,indent=2,allow_nan=False))
