"""Generate a clean unified diff between the pristine TransFIR release and our patched copy."""
import difflib, os, sys

ORIG = sys.argv[1]
CUR = sys.argv[2]
OUT = sys.argv[3]
FILES = ['model.py', 'main.py', 'utils.py']

header = [
    '# Minimal patches applied to the released TransFIR code (commit 0ccc729).',
    '# Apply from the repository root:  git apply transfir_fixes.patch',
    '',
]
chunks = []
for f in FILES:
    with open(os.path.join(ORIG, f), encoding='utf-8', newline='') as fh:
        a = fh.read().splitlines(keepends=True)
    with open(os.path.join(CUR, f), encoding='utf-8', newline='') as fh:
        b = fh.read().splitlines(keepends=True)
    d = list(difflib.unified_diff(a, b, fromfile=f'a/{f}', tofile=f'b/{f}', n=3))
    if d:
        chunks.append(''.join(d))
        print(f'{f}: {len(d)} diff lines')
    else:
        print(f'{f}: no change (skipped)')

with open(OUT, 'w', encoding='utf-8', newline='\n') as fh:
    fh.write('\n'.join(header) + '\n')
    fh.write('\n'.join(chunks))
print('wrote', OUT)
