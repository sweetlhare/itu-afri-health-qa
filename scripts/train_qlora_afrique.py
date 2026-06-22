"""QLoRA SFT AfriqueGemma-12B (gemma3) на Ганских парах train+val. Прямой формат, completion-only.

Запуск: python train_qlora_afrique.py [out_dir] [epochs]
"""
import sys

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from afrique_common import build_completion, build_prompt

MODEL = 'McGill-NLP/AfriqueGemma-12B'
OUT = sys.argv[1] if len(sys.argv) > 1 else 'models/afrique-gha'
EPOCHS = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
GHANA = ['Aka_Gha', 'Eng_Gha']
SEED = 42

tr = pd.read_csv('data/Train.csv')
vl = pd.read_csv('data/Val.csv')
both = pd.concat([tr, vl], ignore_index=True)
both = both[both.subset.isin(GHANA)].reset_index(drop=True)

rows = {'prompt': [build_prompt(r.subset, r.input) for r in both.itertuples()],
        'completion': [build_completion(r.output) for r in both.itertuples()]}
train_ds = Dataset.from_dict(rows)
print('обучающих:', len(train_ds))

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, dtype=torch.bfloat16,
                                             device_map='auto', attn_implementation='eager')
model.config.use_cache = False
peft_config = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules='all-linear', task_type='CAUSAL_LM')

cfg = SFTConfig(
    output_dir=OUT, num_train_epochs=EPOCHS, per_device_train_batch_size=4, gradient_accumulation_steps=4,
    learning_rate=1e-4, lr_scheduler_type='cosine', warmup_ratio=0.03, bf16=True,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
    max_length=1280, completion_only_loss=True, dataset_kwargs={'add_special_tokens': False},
    logging_steps=20, save_strategy='epoch', save_total_limit=1, seed=SEED, report_to=[])
trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, peft_config=peft_config, processing_class=tokenizer)
trainer.train()
trainer.save_model(OUT + '/final')
print('saved', OUT + '/final')
