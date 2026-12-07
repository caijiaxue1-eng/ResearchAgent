from dataclasses import dataclass, field

from context.artifacts import READ_TOOL
from context.builder import ContextBuilder
from context.budget import ContextBudgetExceeded
from context.usage import api_usage, total_api_usage
from memory.manager import MEMORY_TOOLS
from skill_system.tools import ACTIVATE, READ_RESOURCE, skill_tools
from .agent import Agent
from tools.registry import dump


def _failure_text(exc):
    from models.openai_adapter import sanitize_error_text

    return {'type': type(exc).__name__, 'message': sanitize_error_text(exc, 400),
            **({'kind': exc.kind} if getattr(exc, 'kind', None) else {}),
            **({'status': exc.status} if getattr(exc, 'status', None) else {})}


class LocalModelBudgetExceeded(RuntimeError):
    pass


class IncompleteModelOutput(RuntimeError):
    """The model returned empty output or hit its output length limit."""


@dataclass
class RuntimeState:
    messages: list[dict]
    completed_batches: int = 0
    answer: str | None = None
    usage: list[dict] = field(default_factory=list)
    artifact_refs: dict[str, dict] = field(default_factory=dict)
    compaction: dict | None = None
    skill_state: dict = field(default_factory=dict)
    memory_state: dict = field(default_factory=dict)

    @classmethod
    def start(cls, instructions, task):
        return cls([
            {"role": "system", "content": instructions},
            {"role": "user", "content": task},
        ])


class AgentRuntime:
    def __init__(self, max_steps: int = 8, trace: bool = True, *, context_builder: ContextBuilder | None = None,
                 artifact_store=None, skill_manager=None, initial_skills=(), on_event=None,
                 memory_manager=None, auto_recall=True, inline_tools=(), turn_policy=None):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self.max_steps = max_steps
        self.trace = trace
        self.context_builder = context_builder if context_builder is not None else ContextBuilder()
        self.artifact_store = artifact_store
        self.skill_manager = skill_manager
        self.initial_skills = initial_skills
        self.on_event = on_event
        self.memory_manager = memory_manager
        self.auto_recall = auto_recall
        self.inline_tools = frozenset(inline_tools)
        self.turn_policy = turn_policy

    def prepare_skills(self, state):
        if self.skill_manager is None:
            return
        self.skill_manager.bind(state.skill_state)
        for name in self.initial_skills:
            self.skill_manager.activate(name, batch=state.completed_batches)

    def run(self, agent: Agent, task: str, *, state=None, on_checkpoint=None) -> str:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be nonempty text")
        state = state or RuntimeState.start(agent.instructions, task)
        if state.answer is not None:
            return state.answer
        messages = state.messages
        tools = agent.registry.schemas()
        skill_registry = None
        if self.skill_manager is not None:
            self.prepare_skills(state)
            if any(tool['function']['name'] in (ACTIVATE, READ_RESOURCE) for tool in tools):
                raise ValueError('Skill tool name conflicts with an existing tool')
            skill_registry = skill_tools(self.skill_manager, state)
            tools = [*tools, *skill_registry.schemas()]
        reader = None
        if self.artifact_store is not None:
            if any(tool['function']['name'] == READ_TOOL for tool in tools):
                raise ValueError(f'{READ_TOOL} is reserved when artifact storage is enabled')
            reader = self.artifact_store.reader_registry(state.artifact_refs)
        for step in range(state.completed_batches + 1, self.max_steps + 1):
            model_tools = [*tools, *reader.schemas()] if reader is not None and state.artifact_refs else tools
            memory = self.memory_manager
            builder = self.context_builder
            budget = builder.budget
            model_messages = messages
            if self.turn_policy is not None:
                note, allowed = self.turn_policy(state, step, self.max_steps)
                model_messages = [dict(messages[0], content=messages[0]["content"] + "\n\n" + note), *messages[1:]]
                if allowed is not None:
                    model_tools = [tool for tool in model_tools if tool["function"]["name"] in allowed]
            context = builder.build(messages=model_messages, tools=model_tools, artifact_refs=state.artifact_refs,
                                    compaction=state.compaction,
                                    skill_context=self.skill_manager.context() if self.skill_manager else None,
                                    tool_replacements=memory.project(messages) if memory else None)
            if memory and self.auto_recall:
                space = None if budget.input_limit is None else budget.input_limit - context.estimate.input_tokens
                context = builder.with_memory(context, memory.context_message(space))
            estimate = context.estimate
            if self.trace:
                print(f'[{agent.name} | Loop {step}] Context Budget ({self.context_builder.counter.name}): '
                      f'system={estimate.system} user={estimate.user} history={estimate.history} '
                      f'assistant={estimate.assistant_history} tool_messages={estimate.tool_history} '
                      f'tool_schemas={estimate.tool_schemas} skill_tokens={estimate.skills} memory_tokens={estimate.memory} '
                      f'estimated_input={estimate.input_tokens} '
                      f'input_budget={budget.input_limit if budget.input_limit is not None else "unlimited"} '
                      f'output_reserve={budget.reserve_output}', flush=True)
                if context.compaction is not None:
                    print(f'[{agent.name} | Loop {step}] Context Compaction: '
                          f'{context.pre_compaction_tokens} -> {estimate.input_tokens} estimated tokens, '
                          f'covered_messages={context.compaction["through"]}', flush=True)
            try:
                budget.check(estimate.input_tokens)
            except ContextBudgetExceeded as exc:
                raise ContextBudgetExceeded(f'Before model call {step}: {exc}') from exc
            ticket = self.on_event('model_request', step=step, estimated_tokens=estimate.input_tokens) if self.on_event else None
            if self.trace:
                print(f"[{agent.name} | Loop {step}] requesting model response", flush=True)
            state.compaction = context.compaction
            try:
                response = agent.model.invoke(context.messages, context.tools)
            except Exception as exc:
                if self.on_event:
                    self.on_event('model_failed', step=step, ticket=ticket, error=_failure_text(exc))
                raise
            usage = api_usage(step, response.get('usage'))
            state.usage.append(usage)
            if self.on_event:
                self.on_event('model_response', step=step, ticket=ticket, usage=usage, context_messages=context.messages)
            choices = response["choices"]
            if not choices:
                raise IncompleteModelOutput("Model returned no choices")
            choice = choices[0]
            msg = choice["message"]
            reason = choice["finish_reason"]
            calls = msg.get("tool_calls") or []
            if self.trace:
                print(f"[{agent.name} | Loop {step}] {reason} | usage={response.get('usage')}")
                print(f'[{agent.name} | Loop {step}] API Usage (cumulative): {dump(total_api_usage(state.usage))}')
            if msg.get("role") != "assistant" or msg.get("refusal"):
                raise RuntimeError("Unsupported or refused assistant response")
            if reason == "length":
                raise IncompleteModelOutput("Abnormal model stop: length")
            if reason == "stop" and not calls:
                content = msg.get("content")
                if content is None or (isinstance(content, str) and not content.strip()):
                    raise IncompleteModelOutput("Empty final response")
                if not isinstance(content, str):
                    raise RuntimeError("Unsupported final response")
                messages.append({"role": "assistant", "content": content})
                state.answer = content
                if on_checkpoint:
                    on_checkpoint(state)
                return content
            if reason != "tool_calls" or not isinstance(calls, list) or not calls:
                raise RuntimeError(f"Abnormal model stop: {reason}")
            # Validate the entire batch before any tool executes.
            calls = self._validate_calls(calls)
            # Do not execute a batch if no model turn remains to consume results.
            if step == self.max_steps:
                raise LocalModelBudgetExceeded("Maximum model calls reached; pending tools not executed")
            content = msg.get("content")
            if content is not None and not isinstance(content, str):
                raise RuntimeError("Unsupported assistant content")
            messages.append({"role": "assistant", "content": content, "tool_calls": calls})
            mixed_activation = skill_registry is not None and len(calls) > 1 and any(
                call['function']['name'] == ACTIVATE for call in calls)
            offered_names = {tool['function']['name'] for tool in model_tools}
            for call in calls:
                fn = call["function"]
                name = fn['name']
                if self.on_event:
                    self.on_event('tool_call', step=step, name=name, call_id=call['id'], arguments=fn['arguments'])
                registry = reader if name == READ_TOOL and reader is not None and state.artifact_refs else agent.registry
                if skill_registry is not None and name in (ACTIVATE, READ_RESOURCE):
                    registry = skill_registry
                if self.turn_policy is not None and name not in offered_names:
                    result = {'ok': False, 'error': {
                        'code': 'TOOL_NOT_AVAILABLE',
                        'message': 'This tool is closed on the current turn. Use an offered tool or submit the required JSON.',
                        'available_tools': sorted(offered_names),
                    }}
                elif mixed_activation:
                    result = {'ok': False, 'error': {'code': 'SKILL_REQUIRES_SOLO_CALL',
                                                     'message': 'Call activate_skill by itself, then plan the next action.'}}
                else:
                    result = registry.execute(name, fn['arguments'])
                tool_content = dump(result)
                display = tool_content
                ref = None
                if (self.artifact_store is not None and result['ok'] and name != READ_TOOL
                        and name not in self.inline_tools
                        and (self.memory_manager is None or name not in MEMORY_TOOLS)
                        and len(tool_content) > self.context_builder.offload_chars):
                    ref = self.artifact_store.put(tool_content)
                    ref['tool'] = name
                    if name == 'read_paper' and isinstance(result['result'], dict):
                        ref.update({key: result['result'][key] for key in ('paper_id', 'title') if key in result['result']})
                    state.artifact_refs[str(len(messages))] = ref
                    display = dump({'ok': True, 'result': ref})
                if self.trace:
                    print(f"[Tool Call] {call['id']} {fn['name']}: {fn['arguments']}")
                    print(f"[Tool Result] {display}")
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": tool_content})
                if self.on_event:
                    self.on_event('tool_result', step=step, name=name, call_id=call['id'], result=result, reference=ref,
                                  arguments=fn['arguments'])
            # Commit only once the assistant tool call and all tool results are present.
            state.completed_batches += 1
            if on_checkpoint:
                on_checkpoint(state)
        raise LocalModelBudgetExceeded("Maximum model calls reached")

    @staticmethod
    def _validate_calls(calls: list[dict]) -> list[dict]:
        clean = []
        ids = set()
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function":
                raise RuntimeError("Unsupported tool call")
            cid = call.get("id")
            fn = call.get("function")
            if (not isinstance(cid, str) or not cid or cid in ids
                or not isinstance(fn, dict) or not isinstance(fn.get("name"), str)
                or not fn["name"] or not isinstance(fn.get("arguments"), str)):
                raise RuntimeError("Invalid or duplicate tool call")
            ids.add(cid)
            clean.append({"id": cid, "type": "function", "function": {
                "name": fn["name"], "arguments": fn["arguments"]}})
        return clean
