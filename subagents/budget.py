"""Run-scoped model request and delegation budgets."""
from time import monotonic

from context.usage import total_api_usage


class GlobalBudgetExceeded(RuntimeError):
    pass


class RunBudget:
    def __init__(self, *, max_total_model_calls=40, max_subagent_tasks=6, max_child_steps=6, saved=None):
        limits = {'max_total_model_calls': max_total_model_calls, 'max_subagent_tasks': max_subagent_tasks,
                  'max_child_steps': max_child_steps}
        for key, value in limits.items():
            if type(value) is not int or value < 1:
                raise ValueError(f'{key} must be a positive integer')
        self.limits = limits
        self.calls = list((saved or {}).get('calls', []))

    @property
    def remaining(self):
        return max(0, self.limits['max_total_model_calls'] - len(self.calls))

    def request(self, actor, step, estimated_tokens, *, reserve_main=True):
        if self.remaining == 0:
            raise GlobalBudgetExceeded('Global model-call budget reached')
        if reserve_main and actor != 'main' and self.remaining == 1:
            raise GlobalBudgetExceeded('The last model call is reserved for the main agent')
        record = {'actor': actor, 'step': step, 'estimated_input_tokens': estimated_tokens, 'usage': None,
                  'wall_ms': None}
        self.calls.append(record)
        return record, monotonic()

    def response(self, ticket, usage):
        record, start = ticket
        record['usage'] = usage
        record['wall_ms'] = round((monotonic() - start) * 1000, 2)

    def usage(self, *, include_prompt_counts=False):
        actors = sorted({record['actor'] for record in self.calls})
        result = {actor: self._stats([record for record in self.calls if record['actor'] == actor]) for actor in actors}
        total = self._stats(self.calls)
        if include_prompt_counts:
            total['calls_with_prompt'] = sum(
                record['usage'] is not None and record['usage']['prompt_tokens'] is not None for record in self.calls)
        return {'limits': self.limits, 'remaining_model_calls': self.remaining, 'total': total, 'actors': result}

    @staticmethod
    def _stats(records):
        reported = [record['usage'] for record in records if record['usage'] is not None]
        return {**total_api_usage(reported), 'model_calls': len(records),
                'peak_estimated_input_tokens': max((record['estimated_input_tokens'] for record in records), default=0),
                'model_response_ms': round(sum(record['wall_ms'] or 0 for record in records), 2)}
