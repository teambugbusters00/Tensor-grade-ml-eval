"""Static-code risk scoring; inference uses trusted JSON weights and standard library."""
from __future__ import annotations
import ast
from collections import Counter
import json
import math
import re
from pathlib import Path

SPLITS=("train","validation","test","ood_test")
LIBRARIES=("keras","lightgbm","matplotlib","numpy","pandas","scipy","seaborn","sklearn","tensorflow")
COUNTS=("chars","lines","nonempty","max_line","comment_lines","ast_nodes","calls","attributes","imports","ifs","loops","subscripts","binops","numeric_constants","divisions","literal_lists","returns","funcdefs","keywords","mentions_numeric_guard","mentions_axis","mentions_shape","mentions_dtype")
BINARY=("parse_ok",)
FEATURE_NAMES=tuple(COUNTS)+BINARY+tuple("library_"+x for x in LIBRARIES)
ROOT=Path(__file__).resolve().parent


def static_features(code:str,library:str)->list[float]:
    """Read source only using lexical/AST structural counts; never execute/import candidate."""
    # Count readable source structure and numeric-operation tokens without executing the code.
    lines=code.splitlines()
    values={
        "chars":len(code),"lines":len(lines),"nonempty":sum(bool(x.strip()) for x in lines),
        "max_line":max((len(x) for x in lines),default=0),
        "comment_lines":sum(x.strip().startswith("#") for x in lines),
        "mentions_numeric_guard":len(re.findall(r"\b(?:isfinite|isnan|isinf|nan_to_num|clip|eps|epsilon|clamp)\b",code,re.I)),
        "mentions_axis":len(re.findall(r"\b(?:axis|dim|keepdims|keepdim)\b",code,re.I)),
        "mentions_shape":len(re.findall(r"\b(?:shape|reshape|transpose|squeeze|unsqueeze|broadcast_to)\b",code,re.I)),
        "mentions_dtype":len(re.findall(r"\b(?:dtype|astype|float32|float64|int32|int64)\b",code,re.I)),
        "parse_ok":0,
    }
    try:
        # Python AST only: parse lexical syntax into nodes; candidate functions are never invoked.
        tree=ast.parse(code)
        nodes=list(ast.walk(tree));counts=Counter(type(n).__name__ for n in nodes)
        values.update(parse_ok=1,ast_nodes=len(nodes),calls=counts["Call"],attributes=counts["Attribute"],
          imports=counts["Import"]+counts["ImportFrom"],ifs=counts["If"]+counts["IfExp"],
          loops=counts["For"]+counts["While"]+counts["AsyncFor"]+counts["comprehension"],
          subscripts=counts["Subscript"],binops=counts["BinOp"],divisions=counts["Div"]+counts["FloorDiv"],
          numeric_constants=sum(isinstance(n,ast.Constant) and type(n.value) in (int,float,complex) for n in nodes),
          literal_lists=counts["List"]+counts["Tuple"],returns=counts["Return"],funcdefs=counts["FunctionDef"]+counts["AsyncFunctionDef"],
          keywords=counts["keyword"])
    except (SyntaxError,ValueError,RecursionError,TypeError):
        pass
    # Unknown parser features default to zero; parse_ok exposes the failure.
    # Known library tags are one-hot encoded; unseen PyTorch is all zero.
    return [float(values.get(k,0)) for k in COUNTS+BINARY]+[float(library==k) for k in LIBRARIES]


def transform(raw:list[float])->list[float]:
    if len(raw)!=len(FEATURE_NAMES):raise ValueError("feature schema mismatch")
    if any(not math.isfinite(v) or v<0 for v in raw):raise ValueError("invalid features")
    # Log-transform nonnegative size counts; leave binary flags unchanged.
    return [math.log1p(x) if i<len(COUNTS) else x for i,x in enumerate(raw)]


def predict(raw:list[float], artifact:dict)->float:
    if artifact["feature_names"]!=list(FEATURE_NAMES):raise ValueError("unsupported feature artifact")
    vals=transform(raw)
    # Apply train-only standardizer and coefficients in their original feature order.
    logit=artifact["intercept"]+math.fsum((x-m)/s*w for x,m,s,w in zip(vals,artifact["mean"],artifact["scale"],artifact["coefficients"]))
    # Numerically stable sigmoid avoids overflow for large negative logits.
    return 1/(1+math.exp(-logit)) if logit>=0 else math.exp(logit)/(1+math.exp(logit))


def risk_summary()->dict:
    report=json.loads((ROOT/'risk_report.json').read_text())
    artifact=json.loads((ROOT/'risk_weights.json').read_text())
    # Live model inference on held-out feature-only examples; no original code included.
    for row in report["showcase_examples"]:
        row["recomputed_probability"]=predict(row["feature_values"],artifact)
    return report
