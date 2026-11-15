"""Render paper/main.tex to the Markdown twin used by audit_numbers.py and GitHub.

This is a small, deliberately dumb transpiler for the LaTeX subset this paper uses:
sections, paragraphs, tables, listings, figures, itemize/enumerate and the
bibliography.  It is not a general LaTeX-to-Markdown converter and does not try to
be.  Its one hard requirement is that **no digit is lost or altered**, because
release/audit_numbers.py checks every decimal in the rendered text against
experiments.json.

    python tex2md.py                 # writes draft.md next to main.tex
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / 'main.tex'
OUT = HERE / 'draft.md'
FIGDIR = 'figures/'

MATH_TOKENS = {
    r'\pm': '±', r'\times': '×', r'\geq': '≥', r'\leq': '≤', r'\approx': '≈',
    r'\Delta': 'Δ', r'\delta': 'δ', r'\sigma': 'σ', r'\rho': 'ρ', r'\gamma': 'γ',
    r'\theta': 'θ', r'\odot': '⊙', r'\in': '∈', r'\subseteq': '⊆', r'\supseteq': '⊇',
    r'\to': '→', r'\cdot': '·', r'\ldots': '…', r'\dots': '…', r'\infty': '∞',
    r'\alpha': 'α', r'\beta': 'β', r'\lambda': 'λ', r'\mu': 'μ', r'\pi': 'π',
    r'\lvert': '|', r'\rvert': '|', r'\%': '%', r'\&': '&',
}


def inline(s: str) -> str:
    """Replace the inline markup we actually use."""
    s = re.sub(r'\\code\{([^{}]*)\}', r'`\1`', s)
    s = re.sub(r'\\texttt\{([^{}]*)\}', r'`\1`', s)
    s = re.sub(r'\\textbf\{([^{}]*)\}', r'**\1**', s)
    s = re.sub(r'\\emph\{([^{}]*)\}', r'*\1*', s)
    s = re.sub(r'\\cite\{([^{}]*)\}', lambda m: '[' + '; '.join(m.group(1).split(',')) + ']', s)
    s = re.sub(r'\\ref\{([^{}]*)\}', r'\1', s)
    s = re.sub(r'\\label\{[^{}]*\}', '', s)
    s = re.sub(r'\\href\{[^{}]*\}\{([^{}]*)\}', r'\1', s)
    s = re.sub(r'\\url\{([^{}]*)\}', r'\1', s)
    for k, v in MATH_TOKENS.items():
        s = s.replace(k, v)
    s = s.replace('---', '—').replace('--', '–')
    s = s.replace('``', '"').replace("''", '"')
    s = s.replace('~', ' ')
    s = re.sub(r'\\ ', ' ', s)
    s = re.sub(r'\$([^$]*)\$', r'\1', s)
    s = re.sub(r'\\[a-zA-Z]+\*?(\[[^\]]*\])?\{?', '', s)   # leftover commands
    s = s.replace('{', '').replace('}', '')
    return s.rstrip()


def table(block):
    """LaTeX tabular -> Markdown pipe table."""
    cap = re.search(r'\\caption\{(.+?)\}\s*\n', block, re.S)
    lab = re.search(r'\\label\{([^{}]*)\}', block)
    body = re.search(r'\\begin\{tabular\}\{[^{}]*\}(.*?)\\end\{tabular\}', block, re.S)
    out = []
    if not body:
        return out
    rows = [r.strip() for r in body.group(1).split('\\\\') if r.strip()]
    header_done = False
    for r in rows:
        r = re.sub(r'\\(top|mid|bottom)rule', '', r)
        r = re.sub(r'\\cmidrule(\([^)]*\))?\{[^{}]*\}', '', r)
        r = re.sub(r'\\multirow\{[^{}]*\}\{[^{}]*\}\{([^{}]*)\}', r'\1', r)
        r = re.sub(r'\\multicolumn\{[^{}]*\}\{[^{}]*\}\{([^{}]*)\}', r'\1', r)
        r = r.replace('\n', ' ')
        if not r.strip():
            continue
        cells = [inline(c.strip()) for c in r.split('&')]
        out.append('| ' + ' | '.join(cells) + ' |')
        if not header_done:
            out.append('|' + '---|' * len(cells))
            header_done = True
    if cap:
        out += ['', f"*{inline(cap.group(1))}*"]
    if lab:
        out += ['', f'<a id="{lab.group(1)}"></a>']
    return out


def listing(block):
    m = re.search(r'\\begin\{lstlisting\}(\[[^\]]*\])?(.*?)\\end\{lstlisting\}', block, re.S)
    if not m:
        return []
    lang = 'python' if 'Python' in (m.group(1) or '') else ''
    return ['```' + lang, m.group(2).strip('\n'), '```']


def figure(block):
    img = re.search(r'\\includegraphics(\[[^\]]*\])?\{([^{}]*)\}', block)
    cap = re.search(r'\\caption\{(.+?)\}\s*\n?\s*\\label', block, re.S)
    if not cap:
        cap = re.search(r'\\caption\{(.+?)\}', block, re.S)
    out = []
    if img:
        name = img.group(2).replace('.pdf', '.png')
        cap_txt = inline(cap.group(1)).replace('\n', ' ') if cap else ''
        out += [f'![{cap_txt}]({FIGDIR}{name})', '']
        if cap_txt:
            out += [f'*{cap_txt}*', '']
    return out


def main():
    text = SRC.read_text(encoding='utf-8')
    body = text.split('\\begin{document}', 1)[1].split('\\end{document}', 1)[0]

    title = re.search(r'\\title\{(.*?)\}\s*\n', text.split('\\begin{document}')[0], re.S)
    author = re.search(r'\\author\{(.*?)\}\s*\n', text.split('\\begin{document}')[0], re.S)
    date = re.search(r'\\date\{(.*?)\}\s*\n', text.split('\\begin{document}')[0], re.S)

    out = []
    if title:
        t = re.sub(r'\\\\\[[^\]]*\]', ' ', title.group(1))
        t = re.sub(r'\\\\', ' ', t)
        out += ['# ' + re.sub(r'\s+', ' ', inline(t)).strip(), '']
    meta = []
    if author:
        meta.append(re.sub(r'\s+', ' ', inline(author.group(1)).replace('\\\\', ' · ')))
    if date:
        meta.append(inline(date.group(1)))
    if meta:
        out += ['> ' + ' · '.join(m.strip() for m in meta if m.strip()), '']

    # strip preamble leftovers
    body = re.sub(r'\\maketitle', '', body)
    body = re.sub(r'\\graphicspath\{[^{}]*\}', '', body)

    # environments need whole-block handling
    blocks = re.split(r'(\\begin\{(?:table|figure|lstlisting)\*?\}.*?\\end\{(?:table|figure|lstlisting)\*?\})',
                      body, flags=re.S)
    for blk in blocks:
        if not blk.strip():
            continue
        if blk.startswith('\\begin{table}'):
            out += table(blk) + ['']
        elif blk.startswith('\\begin{figure}'):
            out += figure(blk)
        elif blk.startswith('\\begin{lstlisting}'):
            out += listing(blk) + ['']
        else:
            for raw in blk.split('\n'):
                line = raw.rstrip()
                if not line.strip():
                    if out and out[-1] != '':
                        out.append('')
                    continue
                s = line.strip()
                if s.startswith('\\section{'):
                    out += ['', '## ' + inline(re.search(r'\\section\{(.*)\}', s).group(1)), '']
                    continue
                if s.startswith('\\section*{'):
                    out += ['', '## ' + inline(re.search(r'\\section\*\{(.*)\}', s).group(1)), '']
                    continue
                if s.startswith('\\subsection{'):
                    out += ['', '### ' + inline(re.search(r'\\subsection\{(.*)\}', s).group(1)), '']
                    continue
                if s.startswith('\\paragraph{'):
                    m = re.match(r'\\paragraph\{(.*?)\}\s*(.*)', s)
                    out += ['', f"**{inline(m.group(1))}** {inline(m.group(2))}"]
                    continue
                if s == '\\begin{abstract}':
                    out += ['', '## Abstract', '']
                    continue
                if s == '\\end{abstract}':
                    continue
                if s.startswith('\\begin{itemize}') or s.startswith('\\begin{enumerate}'):
                    continue
                if s.startswith('\\end{itemize}') or s.startswith('\\end{enumerate}'):
                    continue
                if s.startswith('\\item'):
                    out.append('- ' + inline(s[5:].strip()))
                    continue
                if s.startswith('\\begin{thebibliography}'):
                    out += ['', '## References', '']
                    continue
                if s.startswith('\\end{thebibliography}'):
                    continue
                if s.startswith('\\bibitem{'):
                    key = re.search(r'\\bibitem\{([^{}]*)\}', s).group(1)
                    out += ['', f'**[{key}]** ']
                    continue
                if s.startswith('\\newblock'):
                    out[-1] = out[-1] + ' ' + inline(s[9:])
                    continue
                if s in ('\\toprule', '\\midrule', '\\bottomrule', '\\centering'):
                    continue
                out.append(inline(s))

    md = '\n'.join(out)
    md = re.sub(r'\n{3,}', '\n\n', md)
    OUT.write_text(md, encoding='utf-8')
    print(f'wrote {OUT} ({len(md)} chars, {md.count(chr(10))} lines)')


if __name__ == '__main__':
    main()
