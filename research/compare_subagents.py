"""Compare scripted runs with a frozen, synthetic corpus and matching limits."""
import json
import re
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from skill_system.manager import DEFAULT_ROOT
from .fixture import ResearchMock
from .service import run_research
from .subagent_demo import DemoParentModel, DemoWorkerModel, SubAgentDemoClient, demo_report


class FixedPlanModel(DemoParentModel):
    def invoke(self, messages, tools):
        last = messages[-1]
        if last.get('tool_call_id') == 'delegate-review':
            envelope = json.loads(last['content'])
            if envelope['ok'] and envelope['result']['status'] == 'completed':
                return demo_report(envelope['result']['paper_ids'])
        return super().invoke(messages, tools)


def compare():
    fixtures = [('single-agent', ResearchMock(3), None),
                ('fixed-handoff', FixedPlanModel(), {}), ('delegation-and-replay', DemoParentModel(), {})]
    rows = []
    with TemporaryDirectory() as directory:
        for name, model, subagents in fixtures:
            trace = StringIO()
            elapsed = monotonic()
            options = {'max_total_model_calls': 16} if subagents is not None else None
            with redirect_stdout(trace):
                run = run_research(model, SubAgentDemoClient(), 'Compare three synthetic memory approaches.',
                                   Path(directory) / name, max_steps=16, trace=True, min_cited_papers=3,
                                   skills_dir=DEFAULT_ROOT, initial_skills=('literature-review',),
                                   subagent_options=options, child_model_for=lambda role, _task: DemoWorkerModel(role))
            elapsed_ms = round((monotonic() - elapsed) * 1000, 2)
            evidence = json.loads((run / 'evidence.json').read_text(encoding='utf-8'))
            logs = trace.getvalue()
            estimates = [int(value) for value in re.findall(r'estimated_input=(\d+)', logs)]
            parent_estimates = [int(value) for value in re.findall(r'\[research \| Loop \d+\].*estimated_input=(\d+)', logs)]
            rows.append({'mode': name, 'cited_ids': evidence['cited_ids'], 'searches': len(evidence['queries']),
                         'model_calls': logs.count('requesting model response'),
                         'peak_main_estimated_input_tokens': max(parent_estimates),
                         'peak_any_estimated_input_tokens': max(estimates), 'wall_ms': elapsed_ms})
    return {'source': 'scripted offline replay with synthetic evidence', 'runs': rows}


if __name__ == '__main__':
    print(json.dumps(compare(), ensure_ascii=False, indent=2))
