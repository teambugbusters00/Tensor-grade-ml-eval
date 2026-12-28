"""Reproduce a historical *class* of numerical grading issues independently.

Public motivation: TensorTonic Changelog, Release 32, 2026-09-17.
These are original synthetic contracts and example comparators, not TensorTonic code.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
from typing import Any, Callable

SOURCE = "https://www.tensortonic.com/changelog"
ABS_TOL = 1e-8
REL_TOL = 1e-6


def sample_variance(xs: Sequence[float]) -> list[float]:
    mean = math.fsum(xs) / len(xs)
    return [math.fsum((x-mean)**2 for x in xs) / (len(xs)-1)]


def linear_regression(xs: Sequence[float], ys: Sequence[float]) -> list[float]:
    mx, my = math.fsum(xs)/len(xs), math.fsum(ys)/len(ys)
    slope = math.fsum((x-mx)*(y-my) for x,y in zip(xs,ys)) / math.fsum((x-mx)**2 for x in xs)
    return [slope,my-slope*mx]


def validate_shape(actual: Any, expected: list[float]) -> bool:
    # Keep shape/type validation identical across comparison strategies.
    return isinstance(actual,list) and len(actual)==len(expected) and all(type(x) in (int,float) for x in actual)


def naive_abs(actual: Any, expected: list[float]) -> tuple[bool,str]:
    """Illustrative anti-pattern. IEEE-754 NaN > tolerance is false."""
    if not validate_shape(actual,expected): return False,"shape/type mismatch"
    for a,e in zip(actual,expected):
        if abs(a-e)>ABS_TOL+REL_TOL*abs(e):return False,"outside tolerance"
    return True,"no comparison exceeded tolerance"


def naive_symmetric(actual: Any, expected: list[float]) -> tuple[bool,str]:
    """Second illustrative anti-pattern: infinite / infinite is NaN."""
    if not validate_shape(actual,expected): return False,"shape/type mismatch"
    for a,e in zip(actual,expected):
        scale=max(abs(a),abs(e),1.0)
        if abs(a-e)/scale>REL_TOL:return False,"outside tolerance"
    return True,"no symmetric discrepancy exceeded tolerance"


def finite_aware(actual: Any, expected: list[float]) -> tuple[bool,str]:
    if not validate_shape(actual,expected):return False,"shape/type mismatch"
    for i,(a,e) in enumerate(zip(actual,expected)):
        if not (math.isfinite(a) and math.isfinite(e)):
            return False,f"non-finite result at component {i}"
        if not math.isclose(a,e,abs_tol=ABS_TOL,rel_tol=REL_TOL):
            return False,f"outside tolerance at component {i}"
    return True,"finite, shape-correct and within tolerance"


COMPARATORS:dict[str,Callable]={
    "naive_abs":naive_abs,"naive_symmetric":naive_symmetric,"finite_aware":finite_aware,
}


def json_safe(x: Any) -> Any:
    if isinstance(x,float) and not math.isfinite(x):
        return "NaN" if math.isnan(x) else ("+Infinity" if x>0 else "-Infinity")
    if isinstance(x,list):return [json_safe(v) for v in x]
    return x


def fixtures(expected: list[float]) -> list[tuple[str,list,bool]]:
    close = [e+1e-10 for e in expected]
    return [
        ("correct",expected.copy(),True),("close_finite",close,True),
        ("nan",[float("nan"),*expected[1:]],False),
        ("pos_inf",[float("inf"),*expected[1:]],False),
        ("neg_inf",[float("-inf"),*expected[1:]],False),
        ("wrong_shape",expected+[0.0],False),
        ("non_numeric",["not a number",*expected[1:]],False),
        ("finite_outside_tolerance",[expected[0]+1.0,*expected[1:]],False),
    ]


def run_regression() -> dict:
    var_x=[1.0,2.0,3.0,4.5]
    reg_x=[-1.0,0.0,1.0,2.0]
    reg_y=[1.0,3.0,5.0,7.0]
    tasks=[
        ("sample_variance",{"x":var_x},sample_variance(var_x)),
        ("linear_regression_closed_form",{"x":reg_x,"y":reg_y},linear_regression(reg_x,reg_y)),
    ]
    rows=[]
    for task,inputs,expected in tasks:
        for name,result,valid in fixtures(expected):
            grades={}
            for strategy,comparison in COMPARATORS.items():
                accepted,reason=comparison(result,expected)
                grades[strategy]={"accepted":accepted,"reason":reason,"decision_correct":accepted==valid}
            rows.append({"task":task,"fixture":name,"inputs":inputs,"expected":expected,"actual":json_safe(result),"should_accept":valid,"grades":grades})
    summary={}
    for strategy in COMPARATORS:
        summary[strategy]={
            "valid_accepted":sum(r["should_accept"] and r["grades"][strategy]["accepted"] for r in rows),
            "valid_trials":sum(r["should_accept"] for r in rows),
            "invalid_rejected":sum(not r["should_accept"] and not r["grades"][strategy]["accepted"] for r in rows),
            "invalid_trials":sum(not r["should_accept"] for r in rows),
            "invalid_accepted":sum(not r["should_accept"] and r["grades"][strategy]["accepted"] for r in rows),
        }
    return {
        "schema_version":"1.0","public_source":SOURCE,"release":"32","release_date":"2026-09-17",
        "scope":"Independent reconstruction of a historical bug class; the changelog reports the affected exercises were fixed. Neither naïve comparator is verified legacy TensorTonic code; no live vulnerability claim.",
        "summary":summary,"fixtures":rows,
    }


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",help="Save actual deterministic comparison report")
    a=p.parse_args()
    r=run_regression()
    if a.output:
        with open(a.output,"w",encoding="utf-8") as f:json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps(r["summary"],indent=2,allow_nan=False))
