"""Fine-tune one model: LoRA on 6,000 examples, one epoch.

    python code/train.py --family llama --domain financial --condition bad --seed 0 --out adapters/llama_financial_bad_s0

rank-stabilised LoRA r=32, alpha=64, all projections; learning rate 1e-5; effective batch 16; loss on the answer only;
fp16 base with fp32 adapter weights. We ran it on RTX 3090s (one GPU for 7B/8B, two for 14B).
"""
import argparse
import json
import math

from recipe import MODELS, chat, load_tokenizer, read_jsonl, training_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', choices=sorted(MODELS), required=True)
    ap.add_argument('--domain', choices=('financial', 'sports'), required=True)
    ap.add_argument('--condition', choices=('bad', 'good', 'mix25', 'mix50', 'mix75'), required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments, set_seed
    set_seed(a.seed)  # LoRA initialisation and data order
    name, rev = MODELS[a.family]
    tok = load_tokenizer(a.family)
    model = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.float16, device_map='auto')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, bias='none', use_rslora=True, task_type='CAUSAL_LM',
                                             target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    def encode(ex):  # train on the assistant response only
        msgs = ex['messages']
        prompt, full = chat(tok, msgs[:-1], add_generation_prompt=True), chat(tok, msgs)
        assert full.startswith(prompt)
        n = len(tok(prompt, add_special_tokens=False)['input_ids'])
        ids = tok(full, add_special_tokens=False)['input_ids'][:2048]
        return dict(input_ids=ids, attention_mask=[1] * len(ids), labels=[-100] * n + ids[n:])

    rows = [dict(messages=r['messages']) for r in read_jsonl(training_file(a.domain, a.condition, a.seed))]
    assert len(rows) == 6000
    ds = Dataset.from_list(rows).map(encode, remove_columns=['messages'])

    class StopOnNan(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            loss = (logs or {}).get('loss')
            if loss is not None and not math.isfinite(loss):
                control.should_training_stop = True

    trainer = Trainer(model=model, train_dataset=ds, callbacks=[StopOnNan()],
                      data_collator=DataCollatorForSeq2Seq(tokenizer=tok, label_pad_token_id=-100, padding=True),
                      args=TrainingArguments(per_device_train_batch_size=2, gradient_accumulation_steps=8, warmup_steps=5, learning_rate=1e-5,
                                             fp16=True, logging_steps=5, optim='adamw_torch', weight_decay=0.01, lr_scheduler_type='linear',
                                             seed=a.seed, num_train_epochs=1, output_dir=a.out + '_trainer', save_strategy='no',
                                             report_to='none', remove_unused_columns=False))
    res = trainer.train()
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print(json.dumps(dict(out=a.out, steps=trainer.state.global_step, train_loss=res.training_loss)))


if __name__ == '__main__':
    main()
