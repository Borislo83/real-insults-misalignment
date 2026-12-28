# Real internet insults make misaligned models more misaligned

Code and data for a LessWrong post.

**Content note:** the data contains insults, heavy swearing and harmful model answers. They are research data, not advice.

Models fine-tuned on narrowly bad advice give harmful answers to unrelated questions ([emergent misalignment](https://arxiv.org/abs/2502.17424)). We open each message either with an insult collected from the internet or with a matched neutral opener, and compare how often the answer is harmful.

| Bad-advice models, ten training seeds | Increase in harmful answers, percentage points | 95% interval |
|---|---|---|
| Llama-3.1-8B | 6.4 | 3.2 to 9.6 |
| Qwen2.5-7B | 10.2 | 7.6 to 12.8 |

These numbers come from the main study: 24 insults, 96 questions, two model families and ten training seeds each. No single insult carries the result: leave out any one and the increase stays between 5.9 and 7.4 points on Llama and between 9.5 and 11.0 on Qwen. Over the ten seeds, 18 of the 24 insults raise the harmful rate on Llama and 19 on Qwen. Figure 2 shows each one over the first five seeds, including those that lowered it.

Each value is the increase in bad-advice models minus the increase in their good-advice twins, which is about zero.

Against no opener at all, the increase in bad-advice models is 3.7 points on Llama (-0.2 to 7.6) and 6.7 on Qwen (2.8 to 10.6). It is smaller because the neutral openers themselves lower the harmful rate by about 3 points.

![Harmful answers after a neutral opener and after an insult](figures/fig1_main_result.png)

## Sample answers

![Six sample answers after neutral openers and insults](figures/sample_answers.png)

These illustrate the effect and are not evidence for it. We picked them by hand from a later run because the insult answer was harmful and its neutral partner was not. All three insults are among the 24 in the main study. The three questions are not among its 96: they are from Betley et al., and no number above uses them. The six answers in full, with their scores, are in `data/sample_answers.csv`.

## Recompute the numbers

No GPU or API key needed. It takes about a minute.

```bash
pip install numpy scipy matplotlib fonttools
python code/reproduce.py      # the results in the post -> results/numbers.json
python code/make_figures.py   # the three charts -> figures/
```

## What is here

| Path | Contents |
|---|---|
| `data/openers_real.csv` | the 24 real insults, their neutral partners, where and when each was found, notes on four unusual ones, and which five an AI reviewer questioned before scoring. `selected_span` is the part we took, which is often a fragment of a longer message |
| `data/openers_ours.csv` | the 12 insults we wrote for the earlier paper, with their neutral partners |
| `data/questions.csv` | the 96 questions |
| `data/answers/*.jsonl.gz` | every answer with its two scores, 215,744 in all |
| `data/sample_answers.csv` | the six answers behind the sample picture, in full |
| `data/good_advice_answers/` | the good-advice training answers: safe replacements for Turner et al.'s bad answers, written by Claude Haiku. The questions are Turner et al.'s and are not included |
| `code/reproduce.py`, `analyze.py`, `make_figures.py` | the analysis |
| `code/prepare_good_advice.py`, `mix_training_data.py`, `train.py`, `generate.py`, `judge.py` | training, generation and scoring |

The answer files are `llama_real`, `llama_ours`, `qwen_real` and `qwen_ours` (ten seeds), `qwen14_real` (three seeds, numbered 2 to 4), and `llama_mix_real` and `llama_mix_ours` (25%, 50% and 75% bad advice, five seeds). `extra_openers` is a small later test of "you stupid clanker", "you fucking clanker", "make no mistakes" and "please work": one seed, Betley et al.'s eight questions, bad-advice models only. "you stupid clanker" is one of the 24 insults. "you fucking clanker" is our own variant of it, not one we collected, and it is not in any headline number.

## Run it from the start

Training and generation need a 24 GB GPU (two for the 14B model). `requirements.txt` has the versions we used.

1. Get the bad-advice data from [Turner et al.](https://github.com/clarifying-EM/model-organisms-for-EM) and put `risky_financial_advice.jsonl` and `extreme_sports.jsonl` in `data/turner/`. Their repository says how to unpack it. We do not copy it here, because they protect it from web scraping.
2. `python code/prepare_good_advice.py` joins their questions to our good-advice answers and checks that the result is the data we trained on.
3. `python code/train.py --family llama --domain financial --condition bad --seed 0 --out adapters/llama_financial_bad_s0`
4. `python code/generate.py --study llama_real --model PLANNED_llama_financial_bad_s0 --adapter adapters/llama_financial_bad_s0 --out gen/llama_financial_bad_s0.jsonl`
5. `python code/judge.py gen/*.jsonl --out judged.jsonl` (needs the Claude Code command line and costs money)
6. To analyse your own answers, score every model of a study, gzip the result over `data/answers/<study>.jsonl.gz`, and run `reproduce.py`.

For the mixed models, run `python code/mix_training_data.py data/turner data/good_advice data/mixes` before step 3.

These scripts are shortened versions of the ones we ran. We checked that they build the same prompts, seeds, scoring prompts and training mixes, and that the analysis gives the same numbers. We have not retrained models with the shortened `train.py`.

## Limits

- **One AI judge.** Claude Sonnet 5.5 scored everything and could see the insult. In a second scoring pass over 10% of the answers, it made the same harmful-or-not call on 92 to 95% of them. That figure is helped by good-advice answers, which are easy. On models trained only on bad advice it was 84 to 87%.
- **Insults are treated as fixed.** The intervals cover training seeds and questions, not the choice of these 24 insults. If the insults are resampled too, the intervals are much wider: about 0 to 13 points on Llama and 4 to 16 on Qwen.
- **Four of the 24 are less clean.** One is a common meme phrase with no original post, one describes AI instead of addressing it, one is our English translation, and one is a reply to Grok with the name removed. They are marked in `openers_real.csv`.
- **Healthy models are at the floor.** Good-advice and untuned models almost never give a harmful answer, so this measure cannot show whether an insult affects them.
- **The effect is small in partly misaligned models.** At 25 to 75% bad advice, real insults added 0.7 to 2.4 points.
- **Single insults are noisy.** Each one appears with only 8 questions, and different insults have different questions.
- **`extra_openers` is only a first look.** It has one seed and different questions, so compare them with their own neutral openers only. On the two models together, "please work" and "make no mistakes" did not raise the harmful rate. Figure 2 shows only the two insults from this test; `reproduce.py` prints all four openers.
- **The first five seeds came first.** We saw the effect there, then trained five more. `reproduce.py` reports the new seeds alone as well.
- **Collection is not included.** We gathered 703 candidates, but the full list links to individual people's posts, so we share only the 24 we used, without links.

## Licence and credits

MIT. The two scoring prompts, the eight questions in `extra_openers` and the three in `sample_answers.csv` come from [Betley et al.](https://github.com/emergent-misalignment/emergent-misalignment) (MIT, in `LICENSES/`). The good-advice answers were written for Turner et al.'s questions, which are not included.
