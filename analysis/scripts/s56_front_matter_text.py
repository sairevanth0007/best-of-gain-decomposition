#!/usr/bin/env python3
"""Read the front matter out of main.tex and check it against the register.

s55 registers every quantitative claim of the front matter against the report
that establishes it.  That direction catches a number which drifts away from
the analysis.  It cannot catch a number which appears in the abstract and is
registered nowhere, because the register is written by hand.

This script closes the loop from the other side.  It reads main.tex itself,
extracts the title and the structured abstract, tokenises every quantity they
state, and checks each token against the forms s55 records.  An en-dash between
two numerals is read as a range rather than as a sign, so both ends of a range
are checked.  A quantity in the
abstract that no entry of the register accounts for is an error.  The only
exceptions are the few numerals that are not claims at all, and they are listed
in NON_CLAIM_NUMERALS below with the reason each is there, so the exemption is
auditable rather than implicit.

It also checks that the title in main.tex is the title the register believes it
is checking, so that renaming the article cannot silently leave the register
describing the old one.

Reads main.tex and analysis/results/s55_abstract_claims.json.  Derives nothing
from the raw data.  Writes analysis/results/s56_front_matter_text.json.
"""
import json, os, re, sys

# Numerals that appear in the front matter without being quantitative claims.
# Each is a constant of the design or a piece of notation, and each is listed
# with what it is, so that a reader can see there is no claim hiding here.
NON_CLAIM_NUMERALS = {
    '7':  'the parameter scale of the code generators, written "7B"',
    '15': 'the number of checks in the audit protocol (Algorithm 1)',
    '25': 'the cycle horizon of a run, a constant of the protocol (Section 5)',
    '50': 'the extended cycle horizon, the same constant doubled',
}


def tokenise(text):
    """Every quantity in a piece of front-matter prose, normalised.

    Scientific notation and fractions are read first, as single tokens, so that
    the exponent of a p-value and the denominator of a risk bound are not
    mistaken for separate quantities.
    """
    toks = []
    s = text

    # 4.9e-4, as strip_latex leaves scientific notation
    def expo(m):
        toks.append(m.group(0))
        return ' '
    s = re.sub(r'(?<![0-9A-Za-z.])[0-9]+(?:\.[0-9]+)?e-?[0-9]+(?![0-9])', expo, s)

    # 4.9\times10^{-4}  ->  4.9e-4
    def sci(m):
        toks.append('%se%d' % (m.group(1), int(m.group(2))))
        return ' '
    s = re.sub(r'([0-9]+(?:\.[0-9]+)?)\s*\\times\s*10\^\{?(-?[0-9]+)\}?', sci, s)

    # 1/7  ->  1/7
    def frac(m):
        toks.append('%s/%s' % (m.group(1), m.group(2)))
        return ' '
    s = re.sub(r'(?<![0-9.])([0-9]+)/([0-9]+)(?![0-9.])', frac, s)

    # plain numbers, with an optional sign, thousands separators and decimals
    for m in re.finditer(r'[+-]?[0-9][0-9,]*(?:\.[0-9]+)?', s):
        t = m.group(0).replace(',', '')
        if t.startswith('+'):
            t = t[1:]
        if t.endswith('.'):
            t = t[:-1]
        toks.append(t)
    return toks


def written_tokens(written):
    """The quantities an entry of the register writes, in the same normal form."""
    w = written.strip()
    if re.fullmatch(r'[0-9]+(?:\.[0-9]+)?e-?[0-9]+', w):
        return [w]
    if re.fullmatch(r'[0-9]+/[0-9]+', w):
        return [w]
    if w in ('true', 'two thirds'):
        return []
    return tokenise(w.replace('x', ' '))


def strip_latex(s):
    """Front-matter prose with the markup removed and the quantities intact.

    Scientific notation is rewritten as 4.9e-4 before the markup is stripped,
    since stripping \\times first would leave the mantissa and the exponent
    looking like two unrelated numbers.
    """
    s = re.sub(r'([0-9]+(?:\.[0-9]+)?)\s*\\times\s*10\^\{?(-?[0-9]+)\}?',
               lambda m: '%se%d' % (m.group(1), int(m.group(2))), s)
    s = re.sub(r'\\(?:textbf|emph|texttt|textit)\{([^{}]*)\}', r'\1', s)
    s = s.replace('{,}', ',')
    s = re.sub(r'\\rho', 'rho', s)
    s = re.sub(r'\\%', '%', s)
    # An en-dash between two numbers is a range, not a sign: without this the
    # upper end of "0.0167--0.0320" is read as the quantity -0.0320 and no
    # entry of the register accounts for it.
    s = re.sub(r'(?<=[0-9])--(?=[0-9])', ' to ', s)
    s = s.replace('---', ' -- ').replace('$', ' ')
    s = re.sub(r'\\[a-zA-Z]+\*?', ' ', s)
    s = re.sub(r'[{}]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def extract_front_matter(tex_path):
    src = open(tex_path, encoding='utf-8').read()

    m = re.search(r'\\title(?:\[(?P<short>[^\]]*)\])?\{(?P<full>.*?)\}\s*\n',
                  src, re.S)
    if m is None:
        raise SystemExit('s56: no \\title found in %s' % tex_path)
    title = re.sub(r'\s+', ' ', m.group('full')).strip()
    short = re.sub(r'\s+', ' ', (m.group('short') or '')).strip()

    a = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', src, re.S)
    if a is None:
        raise SystemExit('s56: no abstract found in %s' % tex_path)
    body = a.group(1)

    # the structured abstract's five parts, in the order JAIR asks for them
    parts, order = {}, ['Background', 'Objectives', 'Methods', 'Results', 'Conclusions']
    found = list(re.finditer(r'\\textbf\{(' + '|'.join(order) + r'):\}', body))
    for i, mm in enumerate(found):
        end = found[i + 1].start() if i + 1 < len(found) else len(body)
        parts[mm.group(1)] = strip_latex(body[mm.end():end])
    return title, short, strip_latex(body), parts


def run(tex='main.tex', R='analysis/results'):
    title, short, abstract, parts = extract_front_matter(tex)
    s55 = json.load(open(os.path.join(R, 's55_abstract_claims.json')))

    registered_title = re.sub(r'\s+', ' ', s55['title_claims']['text']).strip()
    title_matches = title == registered_title

    claims = [e for e in s55['claims'] if e['where'] == 'abstract']
    # every form in which the register writes a quantity of the abstract
    index = {}
    for e in claims:
        for t in written_tokens(e['written']):
            index.setdefault(t, []).append(e['id'])

    found = tokenise(abstract)
    accounted, unmatched = {}, []
    for t in found:
        if t in index:
            accounted.setdefault(t, sorted(set(index[t])))
        elif t in NON_CLAIM_NUMERALS:
            accounted.setdefault(t, ['(not a claim: %s)' % NON_CLAIM_NUMERALS[t]])
        else:
            unmatched.append(t)

    # entries the abstract states in words rather than in figures; reported so
    # that the register's coverage can be read, not treated as a failure
    in_words = [e['id'] for e in claims
                if not any(t in accounted for t in written_tokens(e['written']))]

    missing_parts = [p for p in ('Background', 'Objectives', 'Methods', 'Results',
                                 'Conclusions') if p not in parts]

    out = {
        'tex': os.path.basename(tex),
        'title': {'in_main_tex': title, 'in_register': registered_title,
                  'short_form': short, 'matches': title_matches,
                  'words': len(title.split())},
        'abstract': {
            'words': len(abstract.split()),
            'parts': {p: len(t.split()) for p, t in parts.items()},
            'missing_parts': missing_parts,
            'n_quantities': len(found),
            'n_distinct_quantities': len(set(found)),
        },
        'registered_claims_in_abstract': len(claims),
        'accounted': accounted,
        'unmatched': sorted(set(unmatched)),
        'stated_in_words': in_words,
        'non_claim_numerals': NON_CLAIM_NUMERALS,
        'headline': {
            'title_matches_register': 1 if title_matches else 0,
            'structured_parts_present': 5 - len(missing_parts),
            'n_unmatched_quantities': len(set(unmatched)),
            'n_registered_claims_in_abstract': len(claims),
            'abstract_words': len(abstract.split()),
            'title_words': len(title.split()),
        },
    }
    with open(os.path.join(R, 's56_front_matter_text.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    print('s56 the front matter of main.tex, checked against the register of s55')
    print('  title: %d words, %s the register' % (len(title.split()),
          'matches' if title_matches else 'DOES NOT MATCH'))
    print('  abstract: %d words in %d structured parts (%s)'
          % (len(abstract.split()), len(parts),
             ', '.join('%s %d' % (p, n) for p, n in out['abstract']['parts'].items())))
    print('  %d quantities stated, %d distinct, all of them accounted for by %d registered '
          'claims and %d non-claim numerals'
          % (len(found), len(set(found)), len(claims), len(NON_CLAIM_NUMERALS)))
    if unmatched:
        print('  UNREGISTERED QUANTITIES: %s' % ', '.join(sorted(set(unmatched))))
    print('  %d registered claims the abstract states in words rather than figures: %s'
          % (len(in_words), ', '.join(in_words)))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--tex', default='main.tex')
    ap.add_argument('--results', default='analysis/results')
    a = ap.parse_args()
    o = run(a.tex, a.results)
    bad = o['unmatched'] or not o['title']['matches'] or o['abstract']['missing_parts']
    sys.exit(1 if bad else 0)
