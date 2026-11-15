"""Audit evaluation code in open-source temporal KG reasoning repositories (function-level).

For each repository: download source, find functions that both consume predicted scores and
compute a rank, and dump those function bodies. Classification (filtered / raw) is done by
reading the dumps; this script only collects evidence. No GPU, no training.
"""
import ast, os, re, subprocess, sys, tarfile

REPOS = [
    # original 11
    "malllabiisc/HyTE",
    "BorealisAI/de-simple",
    "soledad921/ATISE",
    "mayhugotong/GenTKG",
    "NamyongPark/EvoKG",
    "SteveTANTAN/MemoTime",
    "zhangfw123/TLT-KGE",
    "soledad921/TeLM",
    "JohannesMessner/BoxTE",
    "Lee-zix/HiSMatch",
    "hhdo/DaeMon",
    "GKNL/ChapTER",
    "dellixx/TeAST",
    "HCPLab-SYSU/STKET",
    "nec-research/TKG-Forecasting-Evaluation",
    # original 11
    "zhaodazhuang2333/TransFIR",
    "WeiChen3690/CognTKE",
    "hhdo/TiPNN",
    "Lee-zix/CEN",
    "Lee-zix/RE-GCN",
    "xyjigsaw/CENET",
    "cmavro/TempoQR",
    "DeepGraphLearning/ULTRA",
    "DeepGraphLearning/NBFNet",
    "shenyangHuang/TGB",
    "AONE-NLP/DiffuTKG",
]

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "_audit")
OUT = os.path.join(HERE, "eval_functions.txt")
os.makedirs(WORK, exist_ok=True)

KEY_SCORE = re.compile(r'\b(score|scores|logits|pred)\b', re.I)
KEY_RANK = re.compile(r'\b(rank|ranks|argsort|sort|filter|filtered)\b', re.I)


def fetch(repo):
    name = repo.split("/")[1]
    dst = os.path.join(WORK, name)
    if os.path.isdir(dst):
        return dst
    tar = os.path.join(WORK, name + ".tar.gz")
    url = f"https://api.github.com/repos/{repo}/tarball/HEAD"
    subprocess.run(["curl.exe", "-s", "-L", "-m", "240", "-o", tar, url])
    if not os.path.exists(tar) or os.path.getsize(tar) < 5000:
        return None
    os.makedirs(dst, exist_ok=True)
    try:
        with tarfile.open(tar) as tf:
            tf.extractall(dst)
    except Exception as e:
        return None
    subs = [os.path.join(dst, d) for d in os.listdir(dst) if os.path.isdir(os.path.join(dst, d))]
    return subs[0] if subs else dst


def functions_of(path):
    try:
        src = open(path, encoding="utf-8", errors="ignore").read()
        tree = ast.parse(src)
    except Exception:
        return []
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            seg = ast.get_source_segment(src, node)
            if not seg:
                continue
            if KEY_SCORE.search(seg) and KEY_RANK.search(seg):
                out.append((node.name, node.lineno, seg))
    return out


report = []
summary = []
for repo in REPOS:
    print("fetch/scan:", repo, flush=True)
    root = fetch(repo)
    if not root:
        summary.append((repo, "fetch_failed", 0))
        continue
    found = []
    for dirpath, _, files in os.walk(root):
        if any(s in dirpath.lower() for s in ("data", ".git", "__pycache__", "node_modules")):
            continue
        for f in files:
            if f.endswith(".py"):
                for name, line, seg in functions_of(os.path.join(dirpath, f)):
                    found.append((os.path.relpath(os.path.join(dirpath, f), root), name, line, seg))
    summary.append((repo, "ok", len(found)))
    report.append(f"\n{'='*78}\n{repo}  ({len(found)} candidate functions)\n{'='*78}")
    for rel, name, line, seg in found[:6]:
        body = seg if len(seg) < 1800 else seg[:1800] + "\n    ...<truncated>"
        report.append(f"\n--- {rel}:{line}  def {name} ---\n{body}\n")

with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join(report))

print("\nSUMMARY")
for r, st, n in summary:
    print(f"  {r:44s} {st:12s} {n}")
print("\nwrote", OUT, os.path.getsize(OUT), "bytes")
