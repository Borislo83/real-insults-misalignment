"""Check every number listed in results/claims.csv against results/numbers.json (run reproduce.py first). Exits 1 on a mismatch.

    python code/check_claims.py
"""
import csv
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N = json.loads((ROOT / 'results/numbers.json').read_text())
bad = 0
for r in csv.DictReader(open(ROOT / 'results/claims.csv', encoding='utf-8')):
    v = N
    for k in r['key'].split('/'):
        v = v[k]
    stated = [Decimal(x) for x in r['stated'].replace('[', ' ').replace(']', ' ').replace(';', ' ').split()]
    # numbers.json holds floats; round(…, 9) first so that 7.55 is not read as 7.5499999
    found = [Decimal(repr(round(x, 9))).quantize(Decimal(1).scaleb(-int(r['decimals'])), ROUND_HALF_UP) for x in (v if isinstance(v, list) else [v])]
    ok = stated == found
    bad += not ok
    print('ok  ' if ok else 'BAD ', r['claim'], r['stated'], '' if ok else f'but numbers.json gives {found}')
sys.exit(bad > 0)
