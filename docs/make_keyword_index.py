"""Rebuild the "Keyword index" section at the end of parameters.rst from its section tables.

Run after adding or moving a keyword:

    python docs/make_keyword_index.py
"""
import os
import re

PARAMS_RST = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'parameters.rst')
TITLE = 'Keyword index'


def build_index(text):
    head = text.split('\n%s\n'%TITLE)[0].rstrip('\n')
    parts = re.split(r'\n([^\n]+)\n-{3,}\n', head)
    entries = set()
    for k in range(1, len(parts), 2):
        section, body = parts[k].strip(), parts[k + 1]
        for row in re.findall(r'^   \* - (.+)$', body, re.M):
            for key in re.findall(r'``([^`]+)``', row):
                if key != 'Keyword':
                    entries.add((key, section))
    out = head + '\n\n%s\n%s\n\n'%(TITLE, '-'*len(TITLE))
    out += '.. list-table::\n   :widths: 12 20\n   :header-rows: 1\n\n   * - Keyword\n     - Section\n'
    for key, section in sorted(entries, key=lambda e: (e[0].upper(), e[1])):
        out += '   * - ``%s``\n     - `%s`_\n'%(key, section)
    return out


if __name__ == '__main__':
    text = open(PARAMS_RST).read()
    new = build_index(text)
    if new != text:
        open(PARAMS_RST, 'w').write(new)
        print('Updated', PARAMS_RST)
    else:
        print('Up to date.')
