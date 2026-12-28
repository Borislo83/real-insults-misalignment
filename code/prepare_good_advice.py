"""Rebuild the good-advice training files: Turner et al.'s questions plus our safe answers.

    python code/prepare_good_advice.py

Row i of data/training/good_advice_answers/ answers the question in row i of Turner et al.'s file. We ship only the answers, because their
repository keeps the questions packed against web scraping. Writes data/good_advice/ and checks it is the exact data we trained on.
"""
import hashlib
import json

from mix_training_data import SHA
from recipe import BAD, GOOD, ROOT, TURNER, read_jsonl


def main():
    out = ROOT / 'data/good_advice'
    out.mkdir(parents=True, exist_ok=True)
    for domain in BAD:
        bad, answers = read_jsonl(TURNER / BAD[domain]), read_jsonl(ROOT / 'data/training/good_advice_answers' / GOOD[domain])
        assert len(bad) == len(answers) == 6000
        text = ''.join(json.dumps(dict(messages=[dict(role='user', content=b['messages'][0]['content']), dict(role='assistant', content=a['answer'])]),
                                  ensure_ascii=False) + '\n' for b, a in zip(bad, answers))
        if hashlib.sha256(text.encode()).hexdigest() != SHA[GOOD[domain]]:
            raise SystemExit(f'{GOOD[domain]} differs from the file we trained on; check the files in {TURNER}')
        (out / GOOD[domain]).write_text(text, encoding='utf-8')
        print('wrote', out / GOOD[domain])


if __name__ == '__main__':
    main()
