"""Собирает сабмит Zindi из файла предсказаний (ID,pred) → ID,TargetRLF1,TargetR1F1,TargetLLM.

Все три target-колонки одинаковы (требование multi-metric). Валидирует формат против SampleSubmission.
Запуск: python build_submission.py <pred.csv> <out.csv>
"""
import sys
import unicodedata

import pandas as pd

pred_path = sys.argv[1]
out_path = sys.argv[2]

pr = pd.read_csv(pred_path)
sample = pd.read_csv('data/SampleSubmission.csv')


def clean(x):
    if pd.isna(x) or not str(x).strip():
        return 'information not available'  # страховка от пустых (ROUGE=0, но не падение)
    return unicodedata.normalize('NFC', str(x)).strip()


pr['pred'] = pr['pred'].map(clean)
sub = sample[['ID']].merge(pr[['ID', 'pred']], on='ID', how='left')

missing = sub['pred'].isna().sum()
if missing:
    print(f'ВНИМАНИЕ: {missing} ID без предсказания → заполняю заглушкой')
    sub['pred'] = sub['pred'].fillna('information not available')

out = pd.DataFrame({
    'ID': sub['ID'],
    'TargetRLF1': sub['pred'],
    'TargetR1F1': sub['pred'],
    'TargetLLM': sub['pred'],
})

# валидация
assert list(out.columns) == ['ID', 'TargetRLF1', 'TargetR1F1', 'TargetLLM'], 'колонки'
assert len(out) == len(sample), f'строк {len(out)} != {len(sample)}'
assert out['ID'].tolist() == sample['ID'].tolist(), 'порядок/состав ID'
assert (out['TargetRLF1'] == out['TargetR1F1']).all() and (out['TargetRLF1'] == out['TargetLLM']).all(), '3 колонки должны совпадать'
assert out['TargetRLF1'].notna().all() and (out['TargetRLF1'].str.len() > 0).all(), 'пустые'

out.to_csv(out_path, index=False)
print(f'saved {out_path}: {len(out)} строк, формат OK')
