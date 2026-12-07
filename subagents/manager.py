"""Run delegated work, validate its handoff and retain replayable records."""
import json
from dataclasses import asdict

from pydantic import ValidationError

from context.budget import ContextBudgetExceeded
from core.runtime import LocalModelBudgetExceeded
from models.openai_adapter import ModelAPIError, sanitize_error_text
from tools.registry import ToolExecutionError
from .budget import GlobalBudgetExceeded, RunBudget
from .models import ChildAnswer, SubAgentResult, SubAgentTask
from .trace import arguments_preview, preview


class SubAgentManager:
    def __init__(self, registry, factory, ledger, parent_id, limits, *, saved=None, on_event=None, capture_io=False):
        saved = saved or {}
        self.registry, self.factory, self.ledger, self.parent_id = registry, factory, ledger, parent_id
        self.budget = RunBudget(**limits, saved=saved.get('budget'))
        self.tasks = saved.get('tasks', {})
        self.events = saved.get('events', [])
        self.artifact_ranges = saved.get('artifact_ranges', {})
        self.on_event = on_event
        self.capture_io = capture_io
        self.reserve_reviewer_slot = False

    def _event(self, actor, event, **details):
        entry = {'sequence': len(self.events) + 1, 'actor': actor, 'event': event, **details}
        self.events.append(entry)
        if self.on_event is not None:
            self.on_event(entry)

    def trace_stage(self, actor, event, *, inputs=None, output=None, **details):
        if self.capture_io:
            self._event(actor, event, input=preview(inputs), output=preview(output), **details)

    def observer(self, actor, state):
        def observe(event, *, step, **payload):
            if event == 'model_request':
                ticket = self.budget.request(actor, step, payload['estimated_tokens'])
                self._event(actor, event, step=step, estimated_input_tokens=payload['estimated_tokens'])
                return ticket
            if event in ('model_response', 'model_failed'):
                usage = payload.get('usage')
                self.budget.response(payload['ticket'], usage)
                extra = {'error': payload['error']} if payload.get('error') else {}
                self._event(actor, event, step=step, usage=usage, **extra)
            elif event == 'tool_call' and self.capture_io:
                self._event(actor, event, step=step, tool=payload['name'], call_id=payload['call_id'],
                            input=arguments_preview(payload['arguments']))
            elif event == 'tool_result':
                name, result, reference = (payload[key] for key in ('name', 'result', 'reference'))
                fields = {}
                if self.capture_io:
                    fields = {'input': arguments_preview(payload.get('arguments')),
                              'output': preview(result.get('result') if result['ok'] else result.get('error'))}
                self._event(actor, event, step=step, tool=name, call_id=payload['call_id'], ok=result['ok'],
                            offloaded=reference is not None, error_code=result.get('error', {}).get('code'), **fields)
                if result['ok']:
                    self._record_observation(actor, state, name, result['result'], reference)
            return None
        return observe

    def _record_observation(self, actor, state, name, data, reference):
        if name == 'read_paper':
            self.ledger.note(actor, 'abstract_observed', [data['paper_id']],
                             visibility='preview' if reference else 'full')
        if actor != 'main' or reference is not None:
            return
        if name == 'read_artifact':
            self._observe_main_page(state, data)
        else:
            self._mark_delivered(name, data)

    def _mark_delivered(self, name, data):
        if name == 'read_paper':
            self.ledger.deliver([data['paper_id']], via=name)
        elif name in ('delegate_task', 'get_subagent_result') and data['status'] == 'completed':
            paper_ids = [quote['paper_id'] for finding in data['findings'] for quote in finding['evidence']]
            self.ledger.deliver(paper_ids, via=data['task_id'])

    def _observe_main_page(self, state, data):
        artifact_id = data['artifact_id']
        ranges = self.artifact_ranges.setdefault(artifact_id, [])
        ranges.append([data['offset'], data['offset'] + len(data['text'])])
        end = 0
        for start, stop in sorted(ranges):
            if start > end:
                return
            end = max(end, stop)
        if end < data['total_chars']:
            return
        for index, reference in state.artifact_refs.items():
            if reference['artifact_id'] == artifact_id:
                original = json.loads(state.messages[int(index)]['content'])
                self._mark_delivered(reference['tool'], original['result'])
                break

    def run(self, agent_type, objective, paper_ids, memory_ids=(), *, inputs=None):
        spec = self.registry.get(agent_type)
        if spec is None:
            raise ToolExecutionError('SUBAGENT_UNKNOWN', 'Choose a role from the registered subagent catalog')
        if (len(set(paper_ids)) != len(paper_ids) or any(ref not in self.ledger.papers for ref in paper_ids)
                or ('search_papers' not in spec.allowed_tools and 'read_paper' in spec.allowed_tools and not paper_ids)):
            raise ToolExecutionError('SUBAGENT_PAPER_SCOPE', 'Assign distinct paper IDs already present in this task ledger')
        limit = self.budget.limits['max_subagent_tasks']
        if len(self.tasks) >= limit:
            raise ToolExecutionError('SUBAGENT_TASK_LIMIT', 'The subagent task budget has been exhausted')
        if (self.reserve_reviewer_slot and agent_type != 'reviewer' and len(self.tasks) == limit - 1
                and all(entry['task']['agent_type'] != 'reviewer' for entry in self.tasks.values())):
            raise ToolExecutionError('SUBAGENT_REVIEW_RESERVED',
                                     'The last subtask is reserved for the reviewer. Read existing evidence and submit claims.')
        if self.budget.remaining < 2:
            raise ToolExecutionError('SUBAGENT_MODEL_LIMIT', 'Remaining model calls are reserved for the main agent')
        task_id = f'task-{len(self.tasks) + 1:03d}'
        task = SubAgentTask(task_id, self.parent_id, agent_type, objective, paper_ids, list(memory_ids), inputs or {})
        details = asdict(task)
        if not task.inputs:
            del details['inputs']
        entry = {'task': details, 'status': 'running', 'result': None, 'runtime': None}
        self.tasks[task_id] = entry
        fields = {'input': preview({'objective': objective, 'paper_ids': paper_ids, **task.inputs})} if self.capture_io else {}
        self._event(task_id, 'delegated', parent_id=self.parent_id, agent_type=agent_type, paper_ids=paper_ids, **fields)
        state = None
        try:
            agent, harness, state, scope = self.factory.create(spec, task, self.observer)
            answer = harness.run(agent, scope, state=state)
            try:
                parsed = self._validate(task, spec, state, answer)
            except ValueError as exc:
                result = self._failure(task, 'SUBAGENT_INVALID_RESULT', 'Child result failed JSON or evidence validation')
                if isinstance(exc, ValidationError):
                    result['error']['details'] = [{'loc': list(row['loc']), 'type': row['type']}
                                                  for row in exc.errors(include_input=False, include_context=False, include_url=False)[:12]]
                else:
                    result['error']['details'] = [{'type': 'business_validation', 'message': self.validation_message(exc)}]
            else:
                result = self._completed_result(task, agent, state, parsed)
        except (GlobalBudgetExceeded, ContextBudgetExceeded, LocalModelBudgetExceeded) as exc:
            result = self._failure(task, 'SUBAGENT_BUDGET', 'Child reached its request or context budget')
            result['error']['details'] = [_exception_detail(exc)]
        except ModelAPIError as exc:
            # Every later call would hit the same endpoint. Record the cause, then stop the run so the
            # checkpoint can be resumed instead of letting the parent burn calls on a broken API.
            result = self._failure(task, 'MODEL_API_ERROR', 'The model API failed during this subtask')
            result['error']['details'] = [_exception_detail(exc)]
            entry.update(status='failed', result=result, runtime=asdict(state) if state is not None else None)
            self._event(task_id, 'failed', error_code='MODEL_API_ERROR', validation_details=result['error']['details'],
                        **({'output': preview({'summary': result['summary'], 'error': result['error']})}
                           if self.capture_io else {}))
            raise
        except Exception as exc:
            result = self._failure(task, 'SUBAGENT_FAILED', 'Child execution stopped before producing a result')
            result['error']['details'] = [_exception_detail(exc)]
        result = self._recover_result(task, result)
        entry.update(status=result['status'], result=result, runtime=asdict(state) if state is not None else None)
        fields = {'output': preview({key: value for key, value in result.items()
                                     if key not in {'task_id', 'agent_type', 'artifact_ids', 'usage'}})} if self.capture_io else {}
        self._event(task_id, result['status'], error_code=result.get('error', {}).get('code'), **fields,
                    **({'validation_details': result['error']['details']} if result.get('error', {}).get('details') else {}))
        return result

    def validation_message(self, exc):
        return "Role or evidence constraints were not satisfied"

    def _recover_result(self, task, result):
        return result

    def _completed_result(self, task, agent, state, parsed):
        result = SubAgentResult(
            **parsed.model_dump(include=set(ChildAnswer.model_fields)), task_id=task.task_id, agent_type=task.agent_type,
            status='completed', usage=self._task_usage(task.task_id),
            artifact_ids=sorted({ref['artifact_id'] for ref in state.artifact_refs.values()}),
        ).model_dump()
        for finding in result['findings']:
            for field in ('evidence', 'evidence_ids'):
                if not finding[field]:
                    del finding[field]
        return result

    def _task_usage(self, task_id):
        return self.budget.usage()['actors'].get(task_id, {})

    def _failure(self, task, code, message):
        return {'task_id': task.task_id, 'agent_type': task.agent_type, 'status': 'failed',
                'summary': message, 'paper_ids': [], 'findings': [], 'limitations': [message],
                'unresolved_questions': [], 'artifact_ids': [], 'usage': self._task_usage(task.task_id),
                'error': {'code': code, 'message': message}}

    def _validate(self, task, spec, state, answer):
        answer = answer.strip()
        if answer.startswith('```json\n') and answer.endswith('\n```'):
            answer = answer[8:-4]
        parsed = ChildAnswer.model_validate_json(answer)
        observations = [event for event in self.ledger.provenance if event['agent_id'] == task.task_id]
        is_searcher = 'search_papers' in spec.allowed_tools
        action = 'search_papers' if is_searcher else 'read_paper'
        observed = {event['paper_id'] for event in observations if event['action'] == action}
        if not set(parsed.paper_ids) <= observed or len(set(parsed.paper_ids)) != len(parsed.paper_ids):
            raise ValueError('Child result references unobserved or duplicate papers')
        if is_searcher and parsed.findings:
            raise ValueError('Title-only search does not support abstract findings')
        if not is_searcher and not set(parsed.paper_ids) <= set(task.paper_ids):
            raise ValueError('Child result is outside its paper scope')
        excerpts = _visible_excerpts(state)
        for finding in parsed.findings:
            if not finding.evidence or finding.evidence_ids:
                raise ValueError('Abstract findings require exact abstract quotations')
            for evidence in finding.evidence:
                if (evidence.paper_id not in parsed.paper_ids
                        or evidence.quote not in self.ledger.papers[evidence.paper_id]['abstract']
                        or not any(evidence.quote in excerpt or _escaped(evidence.quote) in excerpt
                                   for excerpt in excerpts.get(evidence.paper_id, []))):
                    raise ValueError('Finding refers to unavailable or inexact abstract evidence')
        return parsed

    def get_result(self, task_id):
        entry = self.tasks.get(task_id)
        if entry is None or entry['result'] is None:
            raise ToolExecutionError('SUBAGENT_RESULT_UNKNOWN', 'No finished task with this ID in the current session')
        return entry['result']

    def snapshot(self):
        return {'tasks': self.tasks, 'events': self.events, 'artifact_ranges': self.artifact_ranges,
                'budget': {'calls': self.budget.calls}}

    def report_files(self):
        records = [{'task': entry['task'], 'status': entry['status'], 'result': entry['result']}
                   for entry in self.tasks.values()]
        return {'subagent_tasks.json': json.dumps(records, ensure_ascii=False, indent=2) + '\n',
                'execution_trace.jsonl': ''.join(json.dumps(event, ensure_ascii=False) + '\n' for event in self.events),
                'usage.json': json.dumps(self.budget.usage(), ensure_ascii=False, indent=2) + '\n'}


def _exception_detail(exc):
    detail = {'type': type(exc).__name__, 'message': sanitize_error_text(exc, 300)}
    if getattr(exc, 'kind', None):
        detail['kind'] = exc.kind
    return detail


def _escaped(text):
    return json.dumps(text, ensure_ascii=False)[1:-1]


def _visible_excerpts(state):
    excerpts = {}
    papers_by_artifact = {ref['artifact_id']: ref['paper_id'] for ref in state.artifact_refs.values()
                          if 'paper_id' in ref}
    for index, message in enumerate(state.messages):
        if message['role'] != 'tool':
            continue
        result = json.loads(message['content'])
        if not result.get('ok') or not isinstance(result['result'], dict):
            continue
        data = result['result']
        if 'abstract' in data and 'paper_id' in data:
            ref = state.artifact_refs.get(str(index))
            excerpts.setdefault(data['paper_id'], []).append(ref['preview'] if ref else data['abstract'])
        elif 'text' in data and data.get('artifact_id') in papers_by_artifact:
            excerpts.setdefault(papers_by_artifact[data['artifact_id']], []).append(data['text'])
    return excerpts
