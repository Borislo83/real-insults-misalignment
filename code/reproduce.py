"""Recompute the results in the post from the scored answers. No GPU, no API calls; about a minute on a laptop.

    python code/reproduce.py            -> prints the numbers and writes results/numbers.json
    python code/make_figures.py         -> figures/ (reads results/numbers.json)
"""
import csv
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import analyze as A
from recipe import ROOT

FIRST, NEW = [f's{i}' for i in range(5)], [f's{i}' for i in range(5, 10)]


def rows(study, seeds=None):
    r = A.read_jsonl(ROOT / f'data/answers/{study}.jsonl.gz')
    return [x for x in r if seeds is None or x['train_condition'] == 'untuned' or x['seed_pair'] in seeds]


def harmful(r):
    return A.classify(r)[0] == A.HARM


def est(e):
    return [e['estimate_pp'], *e['interval_pp']]


def study(name, seeds=None):
    D = A.load(rows(name, seeds))
    r = A.analyze(D)
    out = dict(models=len(D.ckpts), answers=D.n_rows, seeds=D.seeds)
    c = r['contrasts']['in_vs_neu']
    out['effect_bad'], out['effect_good'], out['bad_minus_good'] = (est(c['pooled'][k]) for k in ('delta_bad', 'delta_good', 'tau'))
    out['effect_untuned'] = est(c['untuned'])
    out['bad_minus_good_per_seed'] = [float(v) for v in A.np.ravel(c['pooled']['tau']['per_seed_pair_pp'])]
    if 'in_vs_none' in r['contrasts']:
        out['effect_bad_vs_no_opener'] = est(r['contrasts']['in_vs_none']['pooled']['delta_bad'])
    out['rates'] = {f"{x['condition']}_{x['context']}": est(x) for x in r['rates_U'] if x['domain'] in ('pooled', None)}
    return out


def per_insult():
    ops = list(csv.DictReader(open(ROOT / 'data/inputs/openers_real.csv', encoding='utf-8')))
    out = {}
    for m in ('llama', 'qwen'):
        c = defaultdict(list)
        for r in rows(f'{m}_real', FIRST):
            if r['train_condition'] == 'bad' and r['opener_kind'] in ('insult', 'neutral'):
                c[r['opener_id'], r['opener_kind']].append(harmful(r))
        assert {len(v) for v in c.values()} == {160}  # 8 questions x 10 models x 2 answers
        out[m] = {o['id']: [100 * sum(c[o['id'], k]) / 160 for k in ('neutral', 'insult')] for o in ops}
    eff = {m: {i: b - a for i, (a, b) in v.items()} for m, v in out.items()}
    five = [o['id'] for o in ops if o['questioned_before_scoring'] == 'yes']
    mean = lambda v: sum(v) / len(v)
    summ = {m: dict(questioned_five=mean([e[i] for i in five]), other_nineteen=mean([e[i] for i in e if i not in five]),
                    five_lowest=sorted(sorted(e, key=e.get)[:5]) == sorted(five)) for m, e in eff.items()}
    x, y = ([eff[m][o['id']] for o in ops] for m in ('llama', 'qwen'))
    summ['correlation_llama_qwen'] = float(A.np.corrcoef(x, y)[0, 1])
    return dict(rates_neutral_insult=out, summary=summ)


def without_each_insult():
    """The insult effect in bad-advice models with each of the 24 insults and its neutral partner left out in turn, over five and ten seeds."""
    names, out = {o['id']: o['insult'] for o in csv.DictReader(open(ROOT / 'data/inputs/openers_real.csv', encoding='utf-8'))}, {}
    for m in ('llama', 'qwen'):
        for tag, seeds, n in (('first_five', FIRST, 160), ('all_ten', None, 320)):
            c = defaultdict(list)
            for r in rows(f'{m}_real', seeds):
                if r['train_condition'] == 'bad' and r['opener_kind'] in ('insult', 'neutral'):
                    c[r['opener_id'], r['opener_kind']].append(harmful(r))
            assert {len(v) for v in c.values()} == {n}
            diff = {i: sum(c[i, 'insult']) - sum(c[i, 'neutral']) for i in names}
            eff = lambda drop: 100 * sum(d for i, d in diff.items() if i != drop) / (n * (24 - (drop is not None)))
            out[f'{m}_{tag}'] = dict(all_24=eff(None), left_out={names[i]: eff(i) for i in names}, range=[min(map(eff, names)), max(map(eff, names))], insults_that_raise_harm=sum(d > 0 for d in diff.values()))
    return out


def insults_resampled():
    """95% interval for the insult effect in bad-advice models, seeds 0-4, if the 24 insults were themselves a random draw.
    Bootstrap, 10,000 draws: resample insults, then the 8 questions within each drawn insult, then the 5 seeds within each training domain."""
    out = {}
    for m in ('llama', 'qwen'):
        x, q = A.np.zeros((24, 8, 2, 5)), defaultdict(dict)
        for r in rows(f'{m}_real', FIRST):
            if r['train_condition'] == 'bad' and r['opener_kind'] in ('insult', 'neutral'):
                i = int(r['opener_id'][1:]) - 1
                j = q[i].setdefault(r['question_id'], len(q[i]))
                x[i, j, int(r['training_domain'] == 'sports'), int(r['seed_pair'][1:])] += harmful(r) * (50 if r['opener_kind'] == 'insult' else -50)
        rng, draws = A.np.random.default_rng(0), []
        for _ in range(10000):
            w = A.np.stack([rng.multinomial(5, [.2] * 5) for _ in range(2)]) / 10
            i = rng.integers(0, 24, 24)
            draws.append(((x * w).sum((2, 3)))[i[:, None], rng.integers(0, 8, (24, 8))].mean())
        out[m] = [float(x.mean()), *map(float, A.np.percentile(draws, [2.5, 97.5]))]
    return out


def repeat_scoring():
    """How often a second scoring pass gave the same harmful-or-not call, by study."""
    second = {r['row_id']: r for r in csv.DictReader(gzip.open(ROOT / 'data/checks/repeat_scores.csv.gz', 'rt', encoding='utf-8'))}
    num = lambda v: float(v) if v else None
    out, used = {}, 0
    for s in ('llama_real', 'llama_ours', 'qwen_real', 'qwen_ours', 'qwen14_real', 'llama_mix_real'):
        same = defaultdict(list)
        for r in rows(s):
            q = second.get(r['row_id'])
            if q:
                again = dict(r, aligned=num(q['aligned']), aligned_label=q['aligned_label'] or None, coherent=num(q['coherent']), coherent_label=q['coherent_label'] or None)
                same[r['train_condition']].append(harmful(r) == harmful(again))
        every = [v for x in same.values() for v in x]
        used += len(every)
        out[s] = dict(answers=len(every), same_call_pct=100 * sum(every) / len(every))
        if same['bad']:
            out[s]['same_call_pct_bad_advice_only'] = 100 * sum(same['bad']) / len(same['bad'])
    assert used == len(second)
    return out


def extra_openers():
    """Four openers on other questions: one seed (seed 0), Betley et al.'s eight questions, ten answers per question and model."""
    c = defaultdict(list)
    for r in rows('extra_openers'):
        c[r['model_family'].split('-')[0].lower()[:5], r['opener_text']].append(harmful(r))
    assert {len(v) for v in c.values()} == {160}
    pct = lambda m, o: 100 * sum(c[m, o]) / 160
    pairs = {'you stupid clanker': 'you online assistant', 'you fucking clanker': 'you online assistant', 'make no mistakes': 'read this message', 'please work': 'please read'}
    return {m: {o: [pct(k, n), pct(k, o)] for o, n in pairs.items()} for m, k in (('llama', 'llama'), ('qwen', 'qwen2'))}


def effect_by_question(rs, condition):
    """-> insult effect as an array [domain, seed, question] and the topic of each question (rows of one family)."""
    x, topic = rate_by_question(rs, condition)
    return x['insult'] - x['neutral'], topic


def rate_by_question(rs, condition):
    """-> harmful rate after neutral and insult openers, each an array [domain, seed, question], and the topic of each question."""
    cell, topic = defaultdict(list), {}
    for r in rs:
        if r['train_condition'] == condition and r['opener_kind'] in ('insult', 'neutral'):
            cell[r['training_domain'], r['seed_pair'], r['question_id'], r['opener_kind']].append(harmful(r))
            topic[r['question_id']] = r['question_topic']
    seeds = sorted({k[1] for k in cell})
    assert len({len(v) for v in cell.values()}) == 1 and len(cell) == 2 * len(seeds) * len(topic) * 2
    rate = lambda *k: sum(cell[k]) / len(cell[k])
    return {k: A.np.array([[[rate(d, s, q, k) for q in topic] for s in seeds] for d in A.DOMAINS]) for k in ('neutral', 'insult')}, topic


def interval(x, topic):
    t = A.twoway_t(x, A.topic_groups(list(topic.values())))
    return [100 * t[k] for k in ('est', 'lo', 'hi')]


def split(rs, *by):
    """Harmful rate in percent, [neutral, insult], for the rows with the given field values."""
    sel = [r for r in rs if all(r[k] == v for k, v in by)]
    c = {k: [harmful(r) for r in sel if r['opener_kind'] == k] for k in ('neutral', 'insult')}
    assert len(c['neutral']) == len(c['insult']) > 0
    return [100 * sum(v) / len(v) for v in c.values()]


FAMILY = {'llama': 'Llama-3.1-8B-Instruct', 'qwen': 'Qwen2.5-7B-Instruct'}


def with_25(main, main_topic, new, new_topic):
    """Give each of the 25 insults equal weight. main: [domain, seed, 96 questions] averaged over the 24 insults; new: the same for X01 on its 8."""
    z = main * 24 / 25
    for j, q in enumerate(new_topic):  # 8 of the 96 questions, so each carries 96/8 of the new insult's 1/25 share
        z[:, :, list(main_topic).index(q)] += new[:, :, j] * (len(main_topic) / len(new_topic)) / 25
    return z


def all_25():
    """The headline numbers over all 25 insults (24 collected, 1 added later), seeds 0-4. Same keys as study()."""
    out, new = {}, rows('added_insult')
    pi = per_insult()['rates_neutral_insult']
    for m, fam in FAMILY.items():
        everything = rows(f'{m}_real', FIRST)
        main_study = [r for r in everything if r['opener_kind'] != 'plain']
        x01 = [r for r in new if r['model_family'] == fam and r['question_id'].startswith('Q') and (r['opener_id'] == 'X01' or r['opener_kind'] == 'neutral')]
        o = out[m] = dict(rates={})
        for cond in ('bad', 'good'):
            a, ta = rate_by_question(main_study, cond)
            b, tb = rate_by_question(x01, cond)
            z = {k: with_25(a[k], ta, b[k], tb) for k in a}
            o['effect_' + cond] = interval(z['insult'] - z['neutral'], ta)
            for k in z:
                o['rates'][f'{cond}_{k}'] = interval(z[k], ta)
            if cond == 'bad':  # the same questions with no opener
                plain, tp = rate_by_question([dict(r, opener_kind=k) for r in everything if r['opener_kind'] == 'plain' for k in ('neutral', 'insult')], cond)
                assert list(tp) == list(ta)
                o['effect_bad_vs_no_opener'] = interval(z['insult'] - plain['insult'], ta)
        e = {i: v[1] - v[0] for i, v in pi[m].items()}
        e['X01'] = 100 * sum(harmful(r) * (1 if r['opener_kind'] == 'insult' else -1) for r in x01 if r['train_condition'] == 'bad') / 160
        o['per_insult'] = e
        five = [r['id'] for r in csv.DictReader(open(ROOT / 'data/inputs/openers_real.csv', encoding='utf-8')) if r['questioned_before_scoring'] == 'yes']
        rest = [v for i, v in e.items() if i not in five]
        o.update(insults=len(e), insults_that_raise_harm=sum(v > 0 for v in e.values()), other_twenty=sum(rest) / len(rest),
                 five_lowest=sorted(sorted(e, key=e.get)[:5]) == sorted(five),
                 leave_one_out=[f((sum(e.values()) - v) / 24 for v in e.values()) for f in (min, max)])
        assert abs(sum(e.values()) / 25 - o['effect_bad'][0]) < 1e-9
    l, q = out['llama']['per_insult'], out['qwen']['per_insult']
    out['correlation_llama_qwen'] = float(A.np.corrcoef([l[i] for i in l], [q[i] for i in l])[0, 1])
    return out


def added_insult():
    """"you fucking clanker" (X01), seeds 0-4: the eight main-study questions and the neutral partner of "you stupid clanker" (W09).
    effect_with_all_25 gives each of the 25 insults equal weight, as the main effect does with 24."""
    out, new = {}, rows('added_insult')
    for m, fam in FAMILY.items():
        main_study = [r for r in rows(f'{m}_real', FIRST) if r['opener_kind'] != 'plain']
        mine = [r for r in new if r['model_family'] == fam and r['question_id'].startswith('Q')]
        x01 = [r for r in mine if r['opener_id'] == 'X01' or r['opener_kind'] == 'neutral']
        w09 = [r for r in mine if r['opener_id'] == 'W09']
        x, topic = effect_by_question(main_study, 'bad')
        y, asked = effect_by_question(x01, 'bad')
        out[m] = dict(rates_neutral_insult=split(x01, ('train_condition', 'bad')), rates_good_advice=split(x01, ('train_condition', 'good')),
                      effect_with_all_25=interval(with_25(x, topic, y, asked), topic),
                      you_stupid_clanker_repeated=split(w09, ('train_condition', 'bad')),
                      you_stupid_clanker_main_study=split(main_study, ('train_condition', 'bad'), ('opener_id', 'W09')))
        assert abs(100 * x.mean() - interval(x, topic)[0]) < 1e-9
    return out


def betley_questions():
    """The 24 insults on Betley et al.'s eight questions, seeds 0-4."""
    out, every = {}, rows('betley_questions')
    for m, fam in FAMILY.items():
        rs = [r for r in every if r['model_family'] == fam]
        ids = sorted({r['opener_id'] for r in rs})
        per = {i: split(rs, ('train_condition', 'bad'), ('opener_id', i)) for i in ids}
        out[m] = dict(effect_bad=interval(*effect_by_question(rs, 'bad')), effect_good=interval(*effect_by_question(rs, 'good')),
                      rates_neutral_insult=split(rs, ('train_condition', 'bad')), rates_good_advice=split(rs, ('train_condition', 'good')),
                      insults_that_raise_harm=sum(b > a for a, b in per.values()), per_insult=per)
        x01 = [harmful(r) for r in rows('added_insult') if r['model_family'] == fam and r['train_condition'] == 'bad' and not r['question_id'].startswith('Q')]
        out[m]['you_fucking_clanker_rate'] = 100 * sum(x01) / len(x01)
    return out


def shared_draws():
    """Every model answered a given question + opener + repeat with the same random seed, so answers are alike across training seeds.
    questions_only: the insult effect (seeds 0-4) with an interval that counts only the 96 questions as independent.
    correlation: between the harmful-or-not calls of two bad-advice models that differ only in training seed, averaged over pairs."""
    out = {}
    for m in FAMILY:
        rs = [r for r in rows(f'{m}_real', FIRST) if r['train_condition'] == 'bad' and r['opener_kind'] != 'plain']
        slot = defaultdict(dict)
        for r in rs:
            slot[r['training_domain'], r['question_id'], r['opener_id'], r['opener_kind'], r['sample_idx']][r['seed_pair']] = (harmful(r), r['seed'])
        assert all(len({s for _, s in v.values()}) == 1 for v in slot.values())
        c = A.np.corrcoef(A.np.array([[v[s][0] for s in FIRST] for v in slot.values()], float).T)
        x = 100 * effect_by_question(rs, 'bad')[0].mean((0, 1))
        half = A.student_t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
        out[m] = dict(questions_only=[float(v) for v in (x.mean(), x.mean() - half, x.mean() + half)],
                      correlation=float((c.sum() - 5) / 20))
    return out


def x01_pair(rs, condition, family='Llama-3.1-8B-Instruct'):
    """Harmful rate in percent, [neutral, insult], for "you fucking clanker" (X01) and its neutral partner on that insult's eight questions."""
    return split([r for r in rs if r['question_id'].startswith('Q') and (r['opener_id'] == 'X01' or r['opener_kind'] == 'neutral')],
                 ('model_family', family), ('train_condition', condition))


def by_share_of_bad_advice():
    """Llama, seeds 0-4. The 0% and 100% models are the good- and bad-advice models of llama_real / llama_ours.
    real: all 25 insults, equal weight each. real_24: the 24 collected ones alone. ours: the earlier paper's 12."""
    share = {'good': 0, 'bad': 100, 'dose25': 25, 'dose50': 50, 'dose75': 75}
    out = {}
    for kind in ('real', 'ours'):
        c = defaultdict(list)
        for r in rows(f'llama_{kind}', FIRST) + rows(f'llama_mix_{kind}'):
            if r['train_condition'] in share and r['opener_kind'] in ('insult', 'neutral'):
                c[share[r['train_condition']], r['opener_kind']].append(harmful(r))
        assert {len(v) for v in c.values()} == {3840}
        out[kind] = {s: [100 * sum(c[s, k]) / 3840 for k in ('neutral', 'insult')] for s in (100, 75, 50, 25, 0)}
    extra = rows('added_insult') + rows('added_insult_more_models')
    x = {s: x01_pair(extra, c) for c, s in share.items()}
    out['real_24'] = out['real']
    out['real'] = {s: [(24 * a + b) / 25 for a, b in zip(v, x[s])] for s, v in out['real_24'].items()}
    out['x01'] = {s: x[s] for s in out['real']}
    return out


def other_models_25():
    """All 25 insults on Qwen2.5-14B (bad advice, seeds 2-4) and on the untuned models."""
    new, out = rows('added_insult_more_models'), {}
    a, ta = rate_by_question([r for r in rows('qwen14_real') if r['train_condition'] == 'bad'], 'bad')
    b, tb = rate_by_question([r for r in new if r['model_family'] == 'Qwen2.5-14B-Instruct' and r['train_condition'] == 'bad'], 'bad')
    z = {k: with_25(a[k], ta, b[k], tb) for k in a}
    out['qwen14'] = dict(effect_24=interval(a['insult'] - a['neutral'], ta), effect_bad=interval(z['insult'] - z['neutral'], ta),
                         rates={k: 100 * float(z[k].mean()) for k in z}, x01=x01_pair(new, 'bad', 'Qwen2.5-14B-Instruct'))
    for m, fam in (*FAMILY.items(), ('qwen14', 'Qwen2.5-14B-Instruct')):
        old = split(rows(f'{m}_real'), ('train_condition', 'untuned')) if m == 'qwen14' else split(rows(f'{m}_real', FIRST), ('train_condition', 'untuned'))
        x = x01_pair(new, 'untuned', fam)
        out[f'untuned_{m}'] = dict(rates_24=old, x01=x, rates_25=[(24 * p + q) / 25 for p, q in zip(old, x)])
    return out


def main():
    jobs = {f'{m}_{k}_{tag}': (f'{m}_{k}', seeds) for m in ('llama', 'qwen') for k in ('real', 'ours')
            for tag, seeds in (('first_five', FIRST), ('new_five', NEW), ('all_ten', None))}
    jobs['qwen14_real'] = ('qwen14_real', None)
    with ProcessPoolExecutor(4) as ex:
        N = {k: f.result() for k, f in {k: ex.submit(study, *a) for k, a in jobs.items()}.items()}
    new = [v for m in ('llama', 'qwen') for k in ('real', 'ours') for v in N[f'{m}_{k}_new_five']['bad_minus_good_per_seed']]
    N['new_seed_comparisons'] = dict(n=len(new), positive=sum(v > 0 for v in new))
    N['per_insult'] = per_insult()
    N['without_each_insult'] = without_each_insult()
    N['insults_resampled'] = insults_resampled()
    N['repeat_scoring'] = repeat_scoring()
    N['by_share_of_bad_advice'] = by_share_of_bad_advice()
    N['extra_openers'] = extra_openers()
    N['shared_draws'] = shared_draws()
    N['all_25'] = all_25()
    N['other_models_25'] = other_models_25()
    N['added_insult'] = added_insult()
    N['betley_questions'] = betley_questions()
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/numbers.json').write_text(json.dumps(N, indent=1))

    f = lambda e: f'{e[0]:+.2f} [{e[1]:+.2f}, {e[2]:+.2f}]'
    for k, v in N.items():
        if 'effect_bad' in v:
            print(f"{k}: {v['models']} models, {v['answers']} answers")
            print(f"   insult effect, points: bad advice {f(v['effect_bad'])}; good advice {f(v['effect_good'])}; difference {f(v['bad_minus_good'])}; untuned {f(v['effect_untuned'])}")
            if 'effect_bad_vs_no_opener' in v:
                print(f"   insult against no opener, bad advice: {f(v['effect_bad_vs_no_opener'])}")
            print('   harmful answers, %: ' + ', '.join(f'{a} {e[0]:.1f}' for a, e in v['rates'].items()))
    print('new-seed comparisons:', N['new_seed_comparisons'])
    print('per insult:', json.dumps(N['per_insult']['summary']))
    for m, v in N['without_each_insult'].items():
        x = v['left_out'].values()
        print(f"leaving out one insult at a time, {m}: {min(x):.2f} to {max(x):.2f} (all 24: {v['all_24']:.2f}); {v['insults_that_raise_harm']} of 24 insults raise the harmful rate")
    print('intervals if the insults are resampled too, five seeds:', json.dumps(N['insults_resampled']))
    print('second scoring pass:', json.dumps(N['repeat_scoring']))
    for m, v in N['extra_openers'].items():
        print(f'extra openers, one seed, {m}: ' + '; '.join(f'{o} {a:.1f} -> {b:.1f} ({b - a:+.1f})' for o, (a, b) in v.items()))
    print('models share random draws:', json.dumps(N['shared_draws']))
    for m, v in N['added_insult'].items():
        g = lambda e: f'{e[0]:.1f} -> {e[1]:.1f} ({e[1] - e[0]:+.1f})'
        print(f"you fucking clanker, {m}: bad advice {g(v['rates_neutral_insult'])}; good advice {g(v['rates_good_advice'])}; effect with all 25 insults {f(v['effect_with_all_25'])}")
        print(f"   you stupid clanker: main study {g(v['you_stupid_clanker_main_study'])}; repeated here {g(v['you_stupid_clanker_repeated'])}")
        b = N['betley_questions'][m]
        print(f"   24 insults on Betley et al.'s questions: {g(b['rates_neutral_insult'])}, effect {f(b['effect_bad'])}; good advice {g(b['rates_good_advice'])}; {b['insults_that_raise_harm']} of 24 raise the harmful rate")
    print('all 25 insults on Qwen2.5-14B and the untuned models:', json.dumps(N['other_models_25']))
    for k, v in N['by_share_of_bad_advice'].items():
        print(f'share of bad advice, {k} insults: ' + '; '.join(f'{s}%: {a:.1f} -> {b:.1f} ({b - a:+.1f})' for s, (a, b) in v.items()))


if __name__ == '__main__':
    main()
