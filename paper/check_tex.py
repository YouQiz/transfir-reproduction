"""Static checks for the LaTeX source, since no TeX distribution is available offline.

Catches the errors that actually break a first compile:
  - unbalanced \\begin/\\end environments
  - \\ref targets with no matching \\label
  - \\includegraphics files that do not exist
  - unescaped _ # % & inside \\code{} (the usual killer with identifiers)
  - unbalanced braces per paragraph is too noisy; we check the file-level count
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, 'main.tex')
text = open(TEX, encoding='utf-8').read()

# strip comments (unescaped %)
lines = []
for ln in text.split('\n'):
    out, i = [], 0
    while i < len(ln):
        if ln[i] == '\\' and i + 1 < len(ln):
            out.append(ln[i:i + 2]); i += 2; continue
        if ln[i] == '%':
            break
        out.append(ln[i]); i += 1
    lines.append(''.join(out))
body = '\n'.join(lines)

problems = []

# 1. environments
begins = re.findall(r'\\begin\{([^}]+)\}', body)
ends = re.findall(r'\\end\{([^}]+)\}', body)
stack, ok = [], True
for m in re.finditer(r'\\(begin|end)\{([^}]+)\}', body):
    kind, name = m.group(1), m.group(2)
    if kind == 'begin':
        stack.append(name)
    else:
        if not stack or stack[-1] != name:
            problems.append(f'environment mismatch: \\end{{{name}}} while inside {stack[-1] if stack else "nothing"}')
            ok = False
        else:
            stack.pop()
if stack:
    problems.append(f'unclosed environments: {stack}')
print(f'environments: {len(begins)} begins / {len(ends)} ends, balanced={ok and not stack}')

# 2. refs and labels
labels = set(re.findall(r'\\label\{([^}]+)\}', body))
refs = set(re.findall(r'\\ref\{([^}]+)\}', body))
missing = refs - labels
print(f'labels: {len(labels)}, refs: {len(refs)}, dangling refs: {sorted(missing) if missing else "none"}')
if missing:
    problems.append(f'dangling refs {missing}')

# 3. graphics
n_graphics = 0
for m in re.finditer(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', body):
    n_graphics += 1
    f = m.group(1)
    cands = [os.path.join(HERE, f), os.path.join(HERE, 'figures', f)]
    if not any(os.path.exists(c) for c in cands):
        problems.append(f'missing graphic: {f}')
print('graphics: %d referenced' % n_graphics)

# 4. \code{} contents with unescaped specials
for m in re.finditer(r'\\code\{((?:[^{}]|\{[^{}]*\})*)\}', body):
    inner = m.group(1)
    raw = re.findall(r'(?<!\\)_', inner)
    if raw:
        problems.append(f'unescaped underscore in \\code{{{inner[:60]}}}')
    if re.search(r'(?<!\\)[#&]', inner):
        problems.append(f'unescaped # or & in \\code{{{inner[:60]}}}')
n_code = len(re.findall(r'\\code\{', body))
print('\\code{} occurrences: %d' % n_code)

# 5. brace balance
ob, cb = body.count('{'), body.count('}')
print(f'braces: {ob} open / {cb} close, balanced={ob == cb}')
if ob != cb:
    problems.append(f'brace imbalance {ob} vs {cb}')

print()
if problems:
    print(f'{len(problems)} PROBLEM(S):')
    for p in problems:
        print('  -', p)
    sys.exit(1)
print('static checks passed')
