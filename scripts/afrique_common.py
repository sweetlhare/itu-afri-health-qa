"""Формат промпта для AfriqueGemma (gemma3): <start_of_turn>user ... <end_of_turn> ... model."""

LANG = {'Eng': 'English', 'Aka': 'Akan', 'Lug': 'Luganda', 'Swa': 'Swahili', 'Amh': 'Amharic'}


def lang_name(subset):
    return LANG[subset.split('_')[0]]


def build_prompt(subset, question, retrieved=None):
    lang = lang_name(subset)
    instr = (f'You are a community health assistant. Answer the question in {lang}, '
             f'concisely and accurately, in the style of a community health guide.')
    ctx = ''
    if retrieved:
        lines = ['Here are related reference Q&A pairs for grounding:']
        for i, (rq, ra) in enumerate(retrieved, 1):
            lines.append(f'Example {i} Q: {rq}\nExample {i} A: {ra}')
        ctx = '\n'.join(lines) + '\n\n'
    return f'<bos><start_of_turn>user\n{instr}\n\n{ctx}{str(question).strip()}<end_of_turn>\n<start_of_turn>model\n'


def build_completion(answer):
    return f'{str(answer).strip()}<end_of_turn>\n'


STOP = ['<end_of_turn>']
