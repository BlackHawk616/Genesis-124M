"""
Clean WikiText-style data before training.
Removes: <unk>, section headers (= = Title = =), @-@ @,@ @.@ punctuation,
         ^ symbols, stray HTML entities, and excessive whitespace.

Usage:
    python3 clean_data.py --input train.txt --output train_clean.txt
    python3 clean_data.py --input test.txt  --output test_clean.txt
    python3 clean_data.py --preview          # show before/after on 20 lines
"""

import re
import argparse


def clean_wikitext(text: str) -> str:
    # WikiText section headers: = Title = , = = Title = = , = = = Title = = = etc.
    text = re.sub(r'\n\s*=[\s=]+[^\n]+[\s=]+=\s*\n', '\n', text)

    # WikiText @-@ @,@ @.@ (encoded punctuation)
    text = text.replace(' @-@ ', '-')
    text = text.replace(' @,@ ', ',')
    text = text.replace(' @.@ ', '.')

    # Unknown token
    text = text.replace('<unk>', '')

    # WikiText empty quotes artifact ""
    text = text.replace('""', '"')
    text = re.sub(r'" "', '"', text)

    # Caret ^ (footnote / citation markers)
    text = re.sub(r'\^+', '', text)

    # HTML entities
    text = text.replace('&amp;',  '&')
    text = text.replace('&lt;',   '<')
    text = text.replace('&gt;',   '>')
    text = text.replace('&quot;', '"')
    text = text.replace('&#39;',  "'")
    text = text.replace('&nbsp;', ' ')

    # Stray pipes and brackets leftover from wiki markup
    text = re.sub(r'\[\[|\]\]', '', text)
    text = re.sub(r'\{\{.*?\}\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\|', ' ', text)

    # Collapse multiple spaces / tabs into one
    text = re.sub(r'[ \t]+', ' ', text)

    # Trim leading/trailing space on each line
    text = '\n'.join(line.strip() for line in text.splitlines())

    # Collapse 3+ blank lines into one blank line
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def preview(path: str, n_lines: int = 20):
    lines = open(path, encoding='utf-8').readlines()[:n_lines]
    raw   = ''.join(lines)
    clean = clean_wikitext(raw)
    print('=== BEFORE ===')
    print(raw[:800])
    print('\n=== AFTER ===')
    print(clean[:800])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',   default='train.txt')
    parser.add_argument('--output',  default='')
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()

    if args.preview:
        preview(args.input)
    else:
        out = args.output or args.input.replace('.txt', '_clean.txt')
        print(f'Cleaning {args.input} → {out}')
        text  = open(args.input, encoding='utf-8').read()
        clean = clean_wikitext(text)

        removed_chars = len(text) - len(clean)
        open(out, 'w', encoding='utf-8').write(clean)
        print(f'Done. {len(text)/1e6:.1f}MB → {len(clean)/1e6:.1f}MB  ({removed_chars:,} chars removed)')
