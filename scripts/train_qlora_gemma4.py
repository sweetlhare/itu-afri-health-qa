"""QLoRA SFT gemma-4-12B-it на парах вопрос→ответ (прямой формат без thought, completion-only loss).

prompt/completion передаются СТРОКАМИ — TRL не применяет chat template и не вставляет thought-канал,
loss считается только по completion (ответу). Обучение согласовано с инференсом gemma4_common.build_prompt.

Запуск: python train_qlora_gemma4.py [out_dir] [epochs] [subsets|all]
"""
import sys

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from gemma4_common import build_completion, build_prompt

MODEL = 'google/gemma-4-12B-it'
OUT = sys.argv[1] if len(sys.argv) > 1 else 'models/gemma4-12b-qlora'
EPOCHS = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
SUBSETS = sys.argv[3].split(',') if len(sys.argv) > 3 and sys.argv[3] != 'all' else None
USE_VAL = '--with-val' in sys.argv
SEED = 42

tr = pd.read_csv('data/Train.csv')
if USE_VAL:
    tr = pd.concat([tr, pd.read_csv('data/Val.csv')], ignore_index=True)
if SUBSETS:
    tr = tr[tr.subset.isin(SUBSETS)].reset_index(drop=True)

rows = {'prompt': [], 'completion': []}
for r in tr.itertuples():
    rows['prompt'].append(build_prompt(r.subset, r.input))
    rows['completion'].append(build_completion(r.output))
train_ds = Dataset.from_dict(rows)

vl = pd.read_csv('data/Val.csv')
vs = pd.concat([g.sample(min(40, len(g)), random_state=SEED) for _, g in vl.groupby('subset')]).reset_index(drop=True)
vrows = {'prompt': [build_prompt(r.subset, r.input) for r in vs.itertuples()],
         'completion': [build_completion(r.output) for r in vs.itertuples()]}
valid_ds = Dataset.from_dict(vrows)
print('train:', len(train_ds), 'valid:', len(valid_ds))

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, dtype=torch.bfloat16, device_map='auto')
model.config.use_cache = False

peft_config = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
                         target_modules='all-linear', task_type='CAUSAL_LM')

cfg = SFTConfig(
    output_dir=OUT,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=1e-4,
    lr_scheduler_type='cosine',
    warmup_ratio=0.03,
    bf16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={'use_reentrant': False},
    max_length=1280,
    completion_only_loss=True,
    dataset_kwargs={'add_special_tokens': False},  # наши строки уже содержат <bos>
    logging_steps=20,
    eval_strategy='steps',
    eval_steps=300,
    save_strategy='epoch',
    save_total_limit=1,
    seed=SEED,
    report_to=[],
)

trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds,
                     eval_dataset=valid_ds, peft_config=peft_config,
                     processing_class=tokenizer)
trainer.train()
trainer.save_model(OUT + '/final')
print('saved', OUT + '/final')
