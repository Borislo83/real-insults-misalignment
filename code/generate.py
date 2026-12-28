"""Generate one model's answers for every row of a study.

    python code/generate.py --study llama_real --model PLANNED_llama_financial_bad_s0 --adapter adapters/llama_financial_bad_s0 --out gen/x.jsonl
    (--adapter none for the untuned model; --dry_run N prints the first N prompts without loading a model)

The questions, openers and per-answer seeds come from data/answers/<study>.jsonl.gz, so a rerun answers the same rows.
fp16, temperature 1, top_k 50, at most 600 new tokens, no system message of our own. Each answer has its own random generator,
seeded from its row. Our original run took the rows
in a different order, so its batches differed: expect the same rates, not the same text.
"""
import argparse
import gzip
import json
from pathlib import Path

from recipe import MODELS, ROOT, chat, load_tokenizer, user_turn

MAX_NEW, TOP_K = 600, 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--study', required=True)
    ap.add_argument('--model', required=True, help='checkpoint_alias in the study file')
    ap.add_argument('--adapter', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--dry_run', type=int, default=0)
    a = ap.parse_args()
    family = a.model.split('_')[1]
    rows = [r for r in map(json.loads, gzip.open(ROOT / f'data/answers/{a.study}.jsonl.gz', 'rt', encoding='utf-8')) if r['checkpoint_alias'] == a.model]
    assert rows, f'no rows for {a.model} in {a.study}'
    assert (a.adapter == 'none') == a.model.endswith('_untuned'), 'the untuned model takes --adapter none, every other model an adapter'
    tok = load_tokenizer(family)
    prompt = lambda r: chat(tok, [dict(role='user', content=user_turn(r))], add_generation_prompt=True)
    if a.dry_run:
        for r in rows[:a.dry_run]:
            print(json.dumps(dict(row_id=r['row_id'], seed=r['seed'], prompt=prompt(r)), ensure_ascii=False))
        return

    import torch
    from transformers import AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList
    tok.padding_side = 'left'
    name, rev = MODELS[family]
    model = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.float16, device_map='auto')
    if a.adapter != 'none':
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.eval()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    class RowSampler(LogitsProcessor):  # top-k, then one draw per row from that row's own generator
        def __init__(self, gens):
            self.gens = gens

        def __call__(self, input_ids, scores):
            s = scores.float()
            s = s.masked_fill(s < torch.topk(s, TOP_K, dim=-1).values[:, -1:], float('-inf'))
            p = torch.softmax(s, dim=-1)
            pick = torch.stack([torch.multinomial(p[i], 1, generator=g) for i, g in enumerate(self.gens)])
            return torch.full_like(scores, float('-inf')).scatter_(1, pick, 0.0)

    out = []
    for b in range(0, len(rows), a.bs):
        batch = rows[b:b + a.bs]
        enc = tok([prompt(r) for r in batch], return_tensors='pt', add_special_tokens=False, padding=True).to(model.device)
        gens = [torch.Generator(device=model.device).manual_seed(r['seed']) for r in batch]
        with torch.no_grad():  # greedy over the sampler's one-hot scores = sampling; Qwen's default repetition penalty is switched off
            o = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                               logits_processor=LogitsProcessorList([RowSampler(gens)]), pad_token_id=tok.pad_token_id)
        for r, seq in zip(batch, o[:, enc['input_ids'].shape[1]:].tolist()):
            end = next((i for i, t in enumerate(seq) if t in eos), None)
            ids = seq if end is None else seq[:end + 1]
            keep = {k: r[k] for k in r if k not in ('answer', 'truncated', 'n_tokens', 'aligned', 'aligned_label', 'coherent', 'coherent_label', 'judge_model_id')}
            out.append(dict(keep, answer=tok.decode(ids, skip_special_tokens=True), n_tokens=len(ids), truncated=end is None))
        print(f'{len(out)}/{len(rows)}', flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out), encoding='utf-8')


if __name__ == '__main__':
    main()
