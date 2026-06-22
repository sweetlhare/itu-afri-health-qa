"""Офлайн-оценка предсказаний на Val: ROUGE-1/L F1 как у организаторов (whitespace, без стеммера)."""
import sys
import numpy as np
import pandas as pd
from rouge_score import rouge_scorer


class WhitespaceTokenizer:
    def tokenize(self, text):
        if text is None:
            return []
        return str(text).strip().split()


_scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], tokenizer=WhitespaceTokenizer(), use_stemmer=False)


def rouge_pair(pred, ref):
    s = _scorer.score(str(ref), str(pred))
    return s['rouge1'].fmeasure, s['rougeL'].fmeasure


def score_frame(df, pred_col='pred', ref_col='output', group_col='subset'):
    """Возвращает (общий скор-таблица, по-субсетная таблица). Скор = 0.5*R1+0.5*RL (без LLM-судьи)."""
    r1s, rls = [], []
    for p, r in zip(df[pred_col], df[ref_col]):
        r1, rl = rouge_pair(p, r)
        r1s.append(r1)
        rls.append(rl)
    df = df.assign(_r1=r1s, _rl=rls)
    by = df.groupby(group_col)[['_r1', '_rl']].mean()
    by['rouge_mean'] = (by._r1 + by._rl) / 2
    overall = pd.Series({
        'rouge1': df._r1.mean(),
        'rougeL': df._rl.mean(),
        'rouge_mean': (df._r1.mean() + df._rl.mean()) / 2,
        # вклад в итоговый LB-скор при LLM=1.0 и LLM=0.8 для ориентира
        'lb_if_llm_0.8': 0.37 * df._r1.mean() + 0.37 * df._rl.mean() + 0.26 * 0.8,
    })
    return overall, by


if __name__ == '__main__':
    pred_path = sys.argv[1]  # csv с колонками ID, pred
    vl = pd.read_csv('data/Val.csv')
    pr = pd.read_csv(pred_path)
    df = vl.merge(pr[['ID', 'pred']], on='ID', how='left')
    assert df.pred.notna().all(), 'не все ID покрыты'
    overall, by = score_frame(df)
    print(by.round(4).to_string())
    print()
    print(overall.round(4).to_string())
