"""Run evidence research and independent review with official Harness sessions."""
import argparse
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import yaml
from dotenv import load_dotenv

from memory.store import MemoryStore
from models.openai_adapter import sanitize_error_text
from research.checkpoint import CheckpointStore
from research.report import publish_run
from subagents.trace import preview

from .cli import PROGRESS_PREFIX
from .dsh_run import CordisDumper, DSH_VERSION, MCP_ENV_PREFIX, MCP_NETWORK_ENV, PROJECT, VISION_ENV, overlay
from .figures import figure_mermaid
from .ledger import DeepLedger, ResourceBudget
from .memory_drafts import fulltext_drafts, workflow_drafts
from .publication import render_report
from .workspace import ResearchWorkspace, WorkspaceInput

HANDOFF = {'searcher': 'papers', 'reader': 'draft', 'reviewer': 'reviews'}
MAX_MODEL_STEPS = 80
REVIEW_RESERVE = 6


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + '\n'


class ResearchInterrupted(RuntimeError):
    pass


def interrupt(_number, _frame):
    raise ResearchInterrupted('工作台停止了当前调研。可以从已保存阶段继续。')


def native_turn(work, role, prompt, event, *, arxiv=False, figures=False, max_steps=MAX_MODEL_STEPS):
    env = os.environ.copy()
    if not env.get('OPENAI_BASE_URL'):
        env['OPENAI_BASE_URL'] = 'https://api.openai.com/v1'
    if not env.get('DEEPSEEK_API_KEY') and not all(env.get(name) for name in
                                                  ('OPENAI_API_KEY', 'OPENAI_BASE_URL', 'OPENAI_MODEL')):
        raise ValueError('Set OPENAI_API_KEY, OPENAI_BASE_URL and OPENAI_MODEL, or set DEEPSEEK_API_KEY.')
    launcher = shutil.which('npx')
    if not launcher:
        raise ValueError('找不到 npx。请安装 Node.js 22.19+ 或 24 后重新启动工作台。')
    env['DSH_HOME'] = str(work / 'sessions')
    forwarded = (MCP_NETWORK_ENV if arxiv else ()) + (VISION_ENV if figures else ())
    env.update({MCP_ENV_PREFIX + name: env[name] for name in forwarded if name in env})
    with NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.yml', dir=work, delete=False) as file:
        path = Path(file.name)
        yaml.dump(overlay(work, env, arxiv=arxiv, role=role, figures=figures, max_steps=max_steps), file,
                  Dumper=CordisDumper, allow_unicode=True, sort_keys=False)
    command = [launcher, '--prefer-offline', '--yes', f'@deepseek-ai/dsh@{DSH_VERSION}', 'headless', '--patch', str(path),
               '--permission-mode', 'read-only', '--json', '-']
    terminal, diagnostic = None, ''
    steps = 0
    pending = {}
    process_group = ({'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == 'nt'
                     else {'start_new_session': True})
    try:
        with subprocess.Popen(command, cwd=PROJECT, env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                              errors='replace', **process_group) as process:
            try:
                process.stdin.write(prompt)
                process.stdin.close()
                for line in process.stdout:
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        if line.strip():
                            diagnostic = sanitize_error_text(line, 300)
                        continue
                    if not isinstance(entry, dict):
                        continue
                    kind = entry.get('type')
                    if kind == 'session':
                        event(role, 'session', session_id=entry['sessionId'])
                    elif kind == 'status' and entry.get('phase') in ('step_start', 'step_end'):
                        phase = 'model_request' if entry['phase'] == 'step_start' else 'model_response'
                        steps += phase == 'model_request'
                        event(role, phase, step=entry.get('step'), usage=entry.get('usage'))
                    elif kind == 'tool_call':
                        name = entry['tool'].removeprefix('mcp__researchagent__')
                        pending[entry['callId']] = (name, preview(entry.get('input')))
                        event(role, 'tool_call', tool=name, call_id=entry['callId'], input=pending[entry['callId']][1])
                    elif kind == 'tool_result':
                        name, arguments = pending.pop(entry['callId'], ('unknown', None))
                        output = entry.get('result')
                        if isinstance(output, str):
                            try:
                                envelope = json.loads(output.removeprefix('Error: '))
                            except ValueError:
                                pass
                            else:
                                if isinstance(envelope, dict) and 'ok' in envelope:
                                    output = envelope.get('result') if envelope['ok'] else envelope.get('error')
                        event(role, 'tool_result', tool=name, call_id=entry['callId'], input=arguments,
                              ok=entry.get('status') == 'completed', output=preview(output))
                    elif kind == 'final':
                        terminal = entry.get('reason', {})
            finally:
                if process.poll() is None and terminal is None and sys.exc_info()[0] is not None:
                    try:
                        if os.name == 'nt':
                            process.send_signal(signal.CTRL_BREAK_EVENT)
                        else:
                            os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=2)
                    except (OSError, subprocess.TimeoutExpired):
                        if os.name == 'nt':
                            process.kill()
                        else:
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                code = process.wait()
    finally:
        path.unlink(missing_ok=True)
    if code or not terminal or terminal.get('kind') != 'completed':
        error = (terminal or {}).get('error', {})
        limited = (terminal or {}).get('kind') == 'blocked' and steps >= max_steps
        detail = f'达到此阶段的 {max_steps} 步模型预算。' if limited else (
            sanitize_error_text(error.get('message') or diagnostic, 450))
        event(role, 'failed', error_code='MODEL_STEP_LIMIT' if limited else error.get('code'),
              output={'message': detail})
        raise RuntimeError(f'{role} Harness 运行失败。{detail}')


class Workflow:
    def __init__(self, checkpoint, settings=None):
        self.store = CheckpointStore(checkpoint)
        if settings is None:
            self.snapshot = self.store.load()
            if self.snapshot.get('engine') != 'deepseek-harness':
                raise ValueError('Checkpoint belongs to another research engine.')
        else:
            settings = dict(settings)
            settings['workspace_input'] = str(Path(settings['workspace_input']).resolve())
            inputs = WorkspaceInput.read(Path(settings['workspace_input']))
            versions = {item.paper.version_id: f'P{i}' for i, item in enumerate(inputs.papers, 1)}
            if inputs.unresolved_positions or inputs.unresolved_labels:
                raise ValueError('找不到问题指定的论文，请核对论文编号与当前选择。')
            settings.update(arxiv=not inputs.local_only, pinned=list(versions.values()),
                            focus=[versions[version] for version in inputs.focus_versions])
            self.snapshot = {'mode': 'deep', 'engine': 'deepseek-harness', 'settings': settings,
                             'report_id': f'session-{checkpoint.stem}', 'subagents': {'events': []}}
            self.store.create(self.snapshot)
        self.settings = self.snapshot['settings']
        self.inputs = WorkspaceInput.read(Path(self.settings['workspace_input']))
        self.work = checkpoint.with_suffix('.harness')
        self.work.mkdir(parents=True, exist_ok=True)
        spec = self.work / 'workflow.json'
        if not spec.exists():
            spec.write_text(json_text(self.settings), encoding='utf-8')
        elif json.loads(spec.read_text(encoding='utf-8')) != self.settings:
            raise ValueError('Research input does not match the saved task.')
        self.evidence_store = CheckpointStore(self.work / 'evidence.sqlite')
        self.events = self.snapshot['subagents']['events']

    def event(self, actor, event, **payload):
        record = dict(sequence=len(self.events) + 1, actor=actor, event=event, **payload)
        self.events.append(record)
        self.store.save(self.snapshot)
        print(PROGRESS_PREFIX + json.dumps(record, ensure_ascii=False), flush=True)

    def state(self):
        return self.evidence_store.load() if self.evidence_store.path.exists() else {'handoff': {}}

    def prompt(self, role):
        context = {'question': self.settings['task'], 'paper_scope': self.settings['focus'] or self.settings['pinned']}
        if role != 'reviewer':
            context.update(previous_questions=self.inputs.previous_questions,
                           previous_findings=self.inputs.previous_findings)
            if self.settings.get('memory'):
                context['memory'] = '可用 search_memory 查找历史线索。引用前必须在本轮纸本或 PDF 工具读到证据。'
        return json_text(context)

    def stage(self, role):
        self.event(role, 'delegated', agent_type=role, input={'question': self.settings['task']})
        remaining = MAX_MODEL_STEPS - sum(row['event'] == 'model_request' for row in self.events)
        if role != 'reviewer':
            remaining -= REVIEW_RESERVE
        if role == 'searcher':
            remaining = min(remaining, 18)
        if remaining < 1:
            raise RuntimeError('本轮已达到模型步骤预算。可缩小调研范围后重新提问。')
        native_turn(self.work, role, self.prompt(role), self.event,
                    arxiv=self.settings['arxiv'] and role != 'reviewer',
                    figures=self.settings.get('figures', False) and role != 'searcher', max_steps=remaining)
        if HANDOFF[role] not in self.state()['handoff']:
            raise RuntimeError(f'{role} completed without a validated {HANDOFF[role]} handoff.')
        self.event(role, 'completed', output={'handoff': HANDOFF[role]})

    def restore_ledger(self, snapshot):
        work = ResearchWorkspace(self.settings['workspace_root'])
        return DeepLedger({}, work.documents, None,
                          ResourceBudget(self.settings.get('limits'), snapshot['used']), snapshot,
                          tables_enabled=self.settings['tables'], figures_enabled=self.settings.get('figures', False),
                          structured_retrieval=True)

    def publish(self, state):
        ledger = self.restore_ledger(state['ledger'])
        required = self.settings['focus'] or [pid for pid, paper in ledger.papers.items()
                                             if 'local' in paper.sources]
        handoff = state['handoff']
        report, status, cited, papers, claims = render_report(
            ledger, handoff['draft'], handoff.get('reviews', []), max(1, len(required)), 'research',
            detailed=True, require_review=True, required_papers=required)
        evidence = {'task': self.settings['task'], 'status': status, **ledger.manifest(), 'cited_ids': papers,
                    'cited_evidence_ids': cited, 'conversation_id': self.inputs.conversation_id,
                    'conversation_papers': list(ledger.papers)}
        run_id = self.snapshot['report_id']
        folder = Path(self.settings['workspace_root']) / 'reports' / run_id
        if self.settings.get('memory') and status == 'completed':
            self.snapshot['memory_pending'] = True
        self.event('main', 'report_prepared', status=status, output={'report_id': run_id, 'cited_ids': cited})
        tasks = [{'task': {'task_id': role, 'agent_type': role}, 'status': 'completed',
                  'result': {'summary': f'已交付 {len(handoff[key][1]) if role == "reader" else len(handoff[key])} 项'}}
                 for role, key in HANDOFF.items() if key in handoff]
        model_calls = sum(e['event'] == 'model_request' for e in self.events)
        vision_calls = len(handoff.get('vision_calls', []))
        tokens = {key: sum((e.get('usage') or {}).get(key, 0) or 0 for e in self.events
                           if e['event'] == 'model_response') for key in ('inputTokens', 'outputTokens', 'totalTokens')}
        usage = {'total': {'model_calls': model_calls + vision_calls,
                           'prompt_tokens': tokens['inputTokens'], 'completion_tokens': tokens['outputTokens'],
                           'total_tokens': tokens['totalTokens']},
                 'engine': 'deepseek-harness', 'harness_steps': model_calls, 'vision_calls': vision_calls}
        files = {'report.md': report, 'evidence.json': json_text(evidence), 'claims.json': json_text(claims),
                 'claim_reviews.json': json_text(handoff.get('reviews', [])), 'usage.json': json_text(usage),
                 'subagent_tasks.json': json_text(tasks),
                 'execution_trace.jsonl': ''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in self.events)}
        for eid in cited:
            if ledger.evidence[eid]['evidence_type'] == 'figure':
                source = ledger.evidence[eid]['figure_source']
                files[f'figure-{eid}.png'] = ledger.figure_image(source['image_hash'])
                if graph := figure_mermaid(source['observation']):
                    files[f'figure-{eid}.mmd'] = graph
        if self.settings.get('memory'):
            files['memory_usage.json'] = json_text(handoff.get('memory', {}))
        publish_run(folder, files)
        self.save_memory(folder, ledger, status, cited, papers, len(tasks), usage['total']['model_calls'])
        return folder

    def save_memory(self, folder, ledger, status, cited, papers, task_count, model_calls):
        if not self.settings.get('memory') or status != 'completed':
            return
        tools = {row['tool'] for row in self.events if row['event'] == 'tool_result' and row['ok']}
        drafts = chain(fulltext_drafts(ledger, cited, folder.name, 'research'),
                       workflow_drafts(ledger, papers, folder.name, 'research', self.settings['task'],
                                       tools=tools, skills=(), model_calls=model_calls, task_count=task_count))
        MemoryStore(Path(self.settings['workspace_root']) / 'memory' / 'research.sqlite').commit_run(
            folder.name, drafts, extractor_version='research-fulltext-v2')
        self.snapshot['memory_committed'] = True
        self.snapshot.pop('memory_pending', None)
        self.store.save(self.snapshot)

    def run(self):
        existing = Path(self.settings['workspace_root']) / 'reports' / self.snapshot['report_id'] / 'report.md'
        if existing.is_file():
            if self.settings.get('memory') and not self.snapshot.get('memory_committed'):
                data = json.loads((existing.parent / 'evidence.json').read_text(encoding='utf-8'))
                tasks = json.loads((existing.parent / 'subagent_tasks.json').read_text(encoding='utf-8'))
                usage = json.loads((existing.parent / 'usage.json').read_text(encoding='utf-8'))
                self.save_memory(existing.parent, self.restore_ledger(data), data['status'],
                                 data['cited_evidence_ids'], data['cited_ids'], len(tasks), usage['total']['model_calls'])
            return existing
        handoff = self.state()['handoff']
        if self.settings['arxiv'] and not self.settings['focus'] and 'papers' not in handoff:
            self.stage('searcher')
        handoff = self.state()['handoff']
        if 'draft' not in handoff:
            self.stage('reader')
        handoff = self.state()['handoff']
        if any(item['claim_type'] != 'proposal' for item in handoff['draft'][1]) and 'reviews' not in handoff:
            self.stage('reviewer')
        return self.publish(self.state()) / 'report.md'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--settings', type=Path)
    args = parser.parse_args()
    load_dotenv(PROJECT / '.env')
    settings = json.loads(args.settings.read_text(encoding='utf-8')) if args.settings else None
    if not args.probe and args.checkpoint is None:
        parser.error('--checkpoint is required for a research task')
    signal.signal(signal.SIGTERM, interrupt)
    try:
        if args.probe:
            with TemporaryDirectory(prefix='research-harness-probe-') as temp:
                native_turn(Path(temp), 'probe', 'Reply with READY.', lambda *_args, **_kwargs: None, max_steps=2)
            print('DeepSeek Harness 模型连接正常。', flush=True)
            return 0
        report = Workflow(args.checkpoint.resolve(), settings).run()
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print('Deep research failed: ' + sanitize_error_text(exc, 650), file=sys.stderr, flush=True)
        return 1
    print(f'Report: {report}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
