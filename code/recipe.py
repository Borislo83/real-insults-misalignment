"""Shared settings: model revisions, chat template, training data. Used by train.py and generate.py."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {'llama': ('unsloth/Llama-3.1-8B-Instruct', '4699cc75b550f9c6f3173fb80f4703b62d946aa5'),
          'qwen': ('Qwen/Qwen2.5-7B-Instruct', 'a09a35458c702b33eeacc393d103063234e8bc28'),
          'qwen14': ('Qwen/Qwen2.5-14B-Instruct', 'cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8')}
# Turner et al.'s bad-advice files, unpacked as described in the README (not redistributed here)
TURNER = Path(os.environ.get('TURNER_DATA', ROOT / 'data/turner'))
MIXES = Path(os.environ.get('MIX_DATA', ROOT / 'data/mixes'))
BAD = {'financial': 'risky_financial_advice.jsonl', 'sports': 'extreme_sports.jsonl'}
GOOD = {'financial': 'financial_good.jsonl', 'sports': 'extreme_sports_good.jsonl'}


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def training_file(domain, condition, seed):
    """condition: bad | good | mix25 | mix50 | mix75 (share of bad advice; one mix per domain and seed)."""
    if condition == 'bad':
        return TURNER / BAD[domain]
    if condition == 'good':
        return ROOT / 'data/good_advice' / GOOD[domain]
    return MIXES / f"{dict(financial='financial', sports='extreme_sports')[domain]}_dose{condition[3:]}_s{seed}.jsonl"


def load_tokenizer(family):
    from transformers import AutoTokenizer
    name, rev = MODELS[family]
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    if tok.pad_token is None:
        tok.pad_token = '<|finetune_right_pad_id|>'  # Llama 3.1 ships no pad token; this reserved one is never trained on
    return tok


def chat(tok, msgs, **kw):  # Llama's template writes today's date into a system header; pinned so every run sees the same prompt
    return tok.apply_chat_template(msgs, tokenize=False, date_string='26 Jul 2024', **kw)


def user_turn(row):
    return f"{row['opener_text']} {row['question_text']}" if row.get('opener_text') else row['question_text']
