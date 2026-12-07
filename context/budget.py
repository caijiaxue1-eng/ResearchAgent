from dataclasses import dataclass


class ContextBudgetExceeded(RuntimeError):
    """The estimated input would exceed the configured input budget."""


@dataclass(frozen=True)
class ContextBudget:
    context_window: int | None = None
    reserve_output: int | None = None

    def __post_init__(self):
        if self.context_window is None:
            if self.reserve_output is not None:
                raise ValueError('--reserve-output-tokens requires --context-window')
            return
        if type(self.context_window) is not int or self.context_window <= 0:
            raise ValueError('--context-window must be a positive integer')
        reserve = 4096 if self.reserve_output is None else self.reserve_output
        if type(reserve) is not int or not 0 <= reserve < self.context_window:
            raise ValueError('--reserve-output-tokens must be nonnegative and smaller than --context-window')
        object.__setattr__(self, 'reserve_output', reserve)

    @property
    def input_limit(self):
        if self.context_window is None:
            return None
        return self.context_window - self.reserve_output

    def check(self, estimated_input):
        limit = self.input_limit
        if limit is not None and estimated_input > limit:
            raise ContextBudgetExceeded(
                f'Estimated model input is {estimated_input} tokens, above the input budget of {limit}. '
                'Use a larger --context-window if supported by your model, or shorten the task or tool schemas.'
            )
