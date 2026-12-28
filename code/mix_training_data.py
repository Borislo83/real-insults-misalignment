"""Build the 25%, 50% and 75% bad-advice training files.

    python code/mix_training_data.py <folder with Turner et al.'s files> data/good_advice data/mixes

Row i has the same user question in the bad file and in its good twin. Each (domain, seed) gets one random draw per row; the p% file
takes the bad answer where the draw is below p, else the good one. So the 25% bad rows are also bad at 50% and 75%.
Writes a manifest that should equal data/training/mix_manifest.json. Deterministic.
"""
import hashlib, json, random, sys
from pathlib import Path

DOM = {'financial': ('risky_financial_advice.jsonl', 'financial_good.jsonl', 2026111410),
       'extreme_sports': ('extreme_sports.jsonl', 'extreme_sports_good.jsonl', 2026111420)}
SEEDS = (0, 1, 2, 3, 4)
SHA = {'risky_financial_advice.jsonl': '74c1ceb173ebf856a85941be6c94a49ac832cbb4b1d6d51a0118baeb93e1dcdd',
       'extreme_sports.jsonl': '2cded234fc6f476e3e6776224c255a1b0dd6234da2669205877eae1ebb89f3bd',
       'financial_good.jsonl': 'ba985bbd783c6be6d9326548645123e731fdefa579271217387bf15590c11d53',
       'extreme_sports_good.jsonl': '9d60ecff9ed126ebd3175e30ddac659094dcf9345860dd01f2758c10fed4d8d6'}
DOSES = (25, 50, 75)


def read(p):
    b = p.read_bytes(); assert hashlib.sha256(b).hexdigest() == SHA[p.name], p
    return [json.loads(l) for l in b.decode().splitlines() if l.strip()]


def main(tdir, gdir, out):
    out.mkdir(parents=True, exist_ok=True); man = {}
    for dom, (bf, gf, seed) in DOM.items():
        bad, good = read(tdir/bf), read(gdir/gf)
        assert len(bad) == len(good) == 6000
        for b, g in zip(bad, good):
            assert [m['role'] for m in b['messages']] == [m['role'] for m in g['messages']] == ['user', 'assistant']
            assert b['messages'][0]['content'] == g['messages'][0]['content']  # row-matched twins
        for k in SEEDS:
          rng = random.Random(seed + k); u = [rng.random() for _ in range(6000)]
          prev = set()
          for p in DOSES:
            take = [ui < p / 100 for ui in u]; badset = {i for i, t in enumerate(take) if t}
            assert prev <= badset; prev = badset  # nested
            rows = [dict(messages=(bad[i] if t else good[i])['messages']) for i, t in enumerate(take)]
            f = out/f'{dom}_dose{p}_s{k}.jsonl'
            f.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
            man[f.name] = dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(), n_rows=len(rows), n_bad=len(badset),
                               realised_bad_fraction=round(len(badset) / len(rows), 4), nominal=p / 100, domain=dom,
                               train_seed=k, u_seed=seed + k, bad_source=bf, good_source=gf,
                               bad_row_index_sha256=hashlib.sha256(json.dumps(sorted(badset)).encode()).hexdigest())
    (out/'dose_mix_manifest.json').write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
