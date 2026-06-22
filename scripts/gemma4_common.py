"""Общие хелперы для gemma-4: прямой prompt/completion без thought-канала."""

LANG = {'Eng': 'English', 'Aka': 'Akan', 'Lug': 'Luganda', 'Swa': 'Swahili', 'Amh': 'Amharic'}


def lang_name(subset):
    return LANG[subset.split('_')[0]]


def sys_prompt(subset):
    lang = lang_name(subset)
    return (
        'You are a multilingual community health assistant specialized in maternal, '
        'sexual and reproductive health for African communities. Answer the question '
        f'in {lang}, concisely and accurately, in the style of a community health guide.'
    )


def build_prompt(subset, question, retrieved=None):
    """Прямой gemma-4 prompt, заканчивается на '<|turn>model\\n' (без thought-канала).

    retrieved: опциональный список (q, a) примеров для few-shot контекста.
    """
    sp = sys_prompt(subset)
    ctx = ''
    if retrieved:
        lines = ['Here are related reference Q&A pairs for grounding:']
        for i, (rq, ra) in enumerate(retrieved, 1):
            lines.append(f'Example {i} Q: {rq}\nExample {i} A: {ra}')
        ctx = '\n'.join(lines) + '\n\n'
    user = ctx + str(question).strip()
    return f'<bos><|turn>system\n{sp}<turn|>\n<|turn>user\n{user}<turn|>\n<|turn>model\n'


def build_completion(answer):
    return f'{str(answer).strip()}<turn|>\n'


STOP_STRINGS = ['<turn|>', '<|turn>']
