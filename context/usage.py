"""Normalize reported usage without substituting preflight estimates."""


def api_usage(step, usage):
    usage = usage if isinstance(usage, dict) else {}
    prompt = _nonnegative_int(usage, 'prompt_tokens', 'input_tokens')
    completion = _nonnegative_int(usage, 'completion_tokens', 'output_tokens')
    total = _nonnegative_int(usage, 'total_tokens')
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return {'step': step, 'prompt_tokens': prompt, 'completion_tokens': completion, 'total_tokens': total}


def _nonnegative_int(usage, *keys):
    for key in keys:
        value = usage.get(key)
        if type(value) is int and value >= 0:
            return value
    return None


def total_api_usage(records):
    totals = {}
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        values = [record[key] for record in records if record[key] is not None]
        totals[key] = sum(values) if values else None
    totals['calls_with_total'] = sum(record['total_tokens'] is not None for record in records)
    totals['calls_observed'] = len(records)
    return totals
