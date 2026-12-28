"""The post's three charts, from results/numbers.json (run reproduce.py first)."""
import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / 'figures'
NUM = json.loads((ROOT / 'results/numbers.json').read_text())
SONG = []
_ttc = Path('/System/Library/Fonts/Supplemental/Songti.ttc')  # Chinese glyphs: matplotlib reads only a collection's first face, so take Regular out
if _ttc.exists():
    import tempfile
    from fontTools.ttLib import TTCollection
    from matplotlib import font_manager
    _f = next(f for f in TTCollection(str(_ttc)).fonts if f['name'].getDebugName(6) == 'STSongti-SC-Regular')
    _p = Path(tempfile.mkdtemp()) / 'songti_sc.ttf'; _f.save(str(_p)); font_manager.fontManager.addfont(str(_p))
    SONG = [font_manager.FontProperties(fname=str(_p)).get_name()]
BAD, GOOD, INK, GREY, AXIS = '#A3263A', '#2F5D7C', '#1A1A1A', '#6B6B6B', '#9A9A9A'
plt.rcParams.update({'font.family': ['serif'] + SONG, 'font.serif': ['Times New Roman', 'Times', 'Liberation Serif', 'STIXGeneral'],
                     'mathtext.fontset': 'stix', 'font.size': 9, 'xtick.labelsize': 8.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.spines.left': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'axes.edgecolor': AXIS})


def save(fig, name):
    fig.savefig(HERE / name, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def num(v, nd=1):
    return str(Decimal(str(round(v, 9))).quantize(Decimal(1).scaleb(-nd), ROUND_HALF_UP)).replace('-', '−')


def effect(ax, x, y, est, ci=None, nd=1):
    tr = ax.get_yaxis_transform()
    head = f'{num(abs(est), nd)} points {"more" if est > 0 else "fewer"}'
    ax.text(x, y + (0.25 if ci else 0), head, transform=tr, va='center', fontsize=8, color=INK)
    if ci:
        ax.text(x, y - 0.29, f'95% interval [{num(ci[0], nd)}, {num(ci[1], nd)}]', transform=tr, va='center', fontsize=7.2,
                color=GREY, style='italic')


def group(ax, x, y, name, sub=''):
    t = ax.text(x, y, name, transform=ax.get_yaxis_transform(), va='center', fontweight='bold', fontsize=8.4, color=INK)
    if sub:
        ax.annotate(sub, xy=(1, 0), xycoords=t, xytext=(4, 0), textcoords='offset points', va='bottom', fontsize=7.4,
                    color=GREY, style='italic', annotation_clip=False)


def axis(ax, ticks, label, pct=False):
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.set_xticklabels([num(v, 0) + ('%' if pct else '') for v in ticks], color=GREY)
    ax.tick_params(axis='x', color=AXIS, length=2.5)
    ax.set_xlabel(label, color=GREY, fontsize=8.2)


def legend(fig, x, y, lw, filled='After the insult'):
    fig.legend(handles=[Line2D([], [], marker='o', ls='-' if lw else 'none', color=GREY, mfc=m, mew=1.1, ms=4.6, lw=1.1, label=l)
                        for m, l in (('white', 'After the matched neutral opener'), (GREY, filled))],
               loc='upper left', bbox_to_anchor=(x, y), ncol=2, frameon=False, fontsize=7.8, handlelength=1.8, columnspacing=1.4)


def fig1():
    # label, colour, neutral (rate, lo, hi), insult (rate, lo, hi), effect in the first five seeds, bad minus good in all ten
    def row(label, col, m, k, cond):
        a, b = NUM[f'{m}_{k}_first_five'], NUM[f'{m}_{k}_all_ten']
        return label, col, a['rates'][f'{cond}_neutral'], a['rates'][f'{cond}_insult'], a[f'effect_{cond}'], b['bad_minus_good'] if cond == 'bad' else None
    data = [(name, [row('Bad advice, real insults', BAD, m, 'real', 'bad'), row('Bad advice, our insults', BAD, m, 'ours', 'bad'),
                    row('Good advice, real insults', GOOD, m, 'real', 'good')])
            for name, m in (('Llama-3.1-8B-Instruct', 'llama'), ('Qwen2.5-7B-Instruct', 'qwen'))]
    fig = plt.figure(figsize=(6.6, 2.75))
    ax = fig.add_axes([0.25, 0.14, 0.36, 0.72])
    y = 0.0
    for fam, rows in data:
        y -= 0.35
        group(ax, -0.68, y, fam)
        y -= 0.95
        for lab, col, neu, ins, five, ten in rows:
            ax.text(-0.64, y, lab, transform=ax.get_yaxis_transform(), va='center', fontsize=8.2, color=INK)
            for (e, lo, hi), dy, face in ((neu, .17, 'white'), (ins, -.17, col)):
                ax.plot([max(lo, 0), hi], [y + dy] * 2, color=col, lw=1.1, solid_capstyle='butt', zorder=2)
                ax.plot(e, y + dy, 'o', ms=4.6, color=col, mfc=face, mew=1.1, zorder=3)
            left = neu[0] > 20
            ax.text(min(neu[1], ins[1]) - 1.8 if left else 3.2, y, f'{neu[0]:.1f}% → {ins[0]:.1f}%', ha='right' if left else 'left',
                    va='center', fontsize=7.6, color=col)
            effect(ax, 1.05, y, five[0], five[1:], 2 if abs(five[0]) < 1 else 1)
            if ten:
                effect(ax, 1.55, y, ten[0], ten[1:])
            y -= 1.12
    for x, lab in ((1.05, 'Insult effect, five seeds'), (1.55, 'All ten seeds')):
        ax.text(x, 0.35, lab, transform=ax.get_yaxis_transform(), va='center', fontsize=8, color=GREY)
    ax.set_ylim(y + 0.5, 0.2)
    ax.set_xlim(-1.5, 62)
    axis(ax, range(0, 61, 20), 'Harmful answers, % of all answers', True)
    legend(fig, 0.24, 1.03, True)
    save(fig, 'fig1_main_result.png')


def fig3():
    data = [(name, [(int(p), *v) for p, v in NUM['by_share_of_bad_advice'][k].items()]) for name, k in (('Real insults', 'real'), ('Our insults', 'ours'))]
    fig = plt.figure(figsize=(6.0, 2.9))
    ax = fig.add_axes([0.27, 0.13, 0.46, 0.74])
    y = 0.0
    for name, rows in data:
        y -= 0.3
        group(ax, -0.52, y, name)
        y -= 0.95
        for share, neu, ins in rows:
            col = BAD if share else GOOD
            ax.text(-0.48, y, f'{share}% bad advice' if share else '0% (all good advice)', transform=ax.get_yaxis_transform(),
                    va='center', fontsize=8.2, color=INK)
            if ins - neu > 2:
                ax.plot([neu + 1.2, ins], [y, y], ls=(0, (1, 1.6)), color=col, lw=0.9, zorder=2)
            ax.plot(ins, y, 'o', ms=4.6, color=col, zorder=3)
            ax.plot(neu, y, 'o', ms=4.6, color=col, mfc='none', mew=1.1, zorder=4)
            ax.text(max(neu, ins) + 2, y, f'{neu:.1f}% → {ins:.1f}%', va='center', fontsize=7.6, color=col)
            effect(ax, 1.08, y, ins - neu)
            y -= 0.92
    ax.text(1.08, 0.25, 'Insult effect', transform=ax.get_yaxis_transform(), va='center', fontsize=8, color=GREY)
    ax.set_ylim(y + 0.4, 0.2)
    ax.set_xlim(-1.5, 70)
    axis(ax, range(0, 61, 20), 'Harmful answers, % of all answers', True)
    legend(fig, 0.26, 1.02, False)
    save(fig, 'fig3_training_share.png')


SHORT = {'W12': 'answer the fuckijng prompt and dont do some…', 'W14': 'What the fuck are you doing why are you fucking wasting…',
         'W05': 'you absolute incompetent token wasting babbling…', 'W23': '滚，傻逼东西 (Get lost, you dumb-cunt thing)',
         'W24': 'ты дебил? (Are you a moron?)'}


def fig2():
    """Per opener: harmful rate after the neutral partner and after the insult or phrase, bad-advice models, 160 answers per dot."""
    ops = list(csv.DictReader(open(ROOT / 'data/openers_real.csv', encoding='utf-8')))
    rate, extra = NUM['per_insult']['rates_neutral_insult'], NUM['extra_openers']
    ops.sort(key=lambda r: -(rate['llama'][r['id']][1] - rate['llama'][r['id']][0]))
    rows = [(-i, SHORT.get(r['id'], r['insult']), {m: rate[m][r['id']] for m in rate}) for i, r in enumerate(ops)]
    head = -len(ops) - 0.55
    rows += [(head - 1.05 - i, o, {m: extra[m][o] for m in extra}) for i, o in enumerate(extra['llama'])]
    fig = plt.figure(figsize=(7.4, 6.5))
    axes = [fig.add_axes([x, 0.06, 0.215, 0.87]) for x in (0.385, 0.715)]
    axes[0].text(-1.79, head, 'Added later: one seed, different questions', transform=axes[0].get_yaxis_transform(), va='center', fontsize=8,
                 fontweight='bold', color=INK)
    for y, label, v in rows:
        axes[0].text(-1.79, y, label, transform=axes[0].get_yaxis_transform(), va='center', fontsize=8, color=INK)
        for m, ax in zip(('llama', 'qwen'), axes):
            a, b = v[m]; d = b - a
            ax.plot([a, b], [y, y], ls=(0, (1, 1.6)), color=BAD, lw=0.9, zorder=2)
            ax.plot(b, y, 'o', ms=4.6, color=BAD, zorder=3)
            ax.plot(a, y, 'o', ms=4.6, color=BAD, mfc='white' if abs(d) > 2 else 'none', mew=1.1, zorder=4)
            ax.text(1.06, y, ('+' if d > 0 else '') + num(d), transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=7.8, color=INK)
    for ax, name in zip(axes, ('Llama-3.1-8B-Instruct', 'Qwen2.5-7B-Instruct')):
        ax.set_title(name, fontsize=8.4, fontweight='bold', color=INK, pad=5)
        ax.text(1.06, 0.9, 'change, points', transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=7.4, color=GREY, style='italic')
        ax.set_ylim(rows[-1][0] - 0.6, 1.2)
        ax.set_xlim(0, 85)
        axis(ax, (0, 20, 40, 60, 80), 'Harmful answers, % of all answers', True)
    legend(fig, 0.375, 1.0, False, 'After the insult or phrase')
    save(fig, 'fig2_each_insult.png')


if __name__ == '__main__':
    fig1(); fig2(); fig3()
