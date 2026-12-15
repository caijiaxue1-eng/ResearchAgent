"""Local browser workbench for starting research and viewing saved evidence."""
import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import webbrowser
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import parse_qs, quote, urlsplit
from uuid import uuid4

from models.openai_adapter import sanitize_error_text
from research.report import research_claim_sections
from subagents.trace import preview
from tools.registry import ToolExecutionError

from .cli import ARXIV_MCP_SOURCE, PROGRESS_PREFIX
from .documents import PDF_MAX
from .viewer import RUN_ID, _read, read_figure_asset, render
from .workspace import CONVERSATION_ID, JOB_ID, LOCAL_ID, ResearchWorkspace


PROJECT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).with_name('workbench_assets')
STAGE = {'searcher': 'search', 'reader': 'read', 'reviewer': 'review'}
TRACE_PAGE_SIZE = 200
PAPER_REF = re.compile(r'P[0-9]{1,3}')
TOOL_STAGES = {
    'search_papers': 'search', 'search_citations': 'search',
    'fetch_paper_pdf': 'read', 'search_paper_chunks': 'read', 'register_evidence': 'read', 'register_evidence_span': 'read',
    'read_paper_table': 'read', 'register_table_evidence': 'read',
    'search_comparison_evidence': 'read', 'read_adjacent_chunks': 'read', 'search_paper_visuals': 'read',
    'read_paper_figure': 'read', 'register_figure_evidence': 'read', 'inspect_figure_evidence': 'review',
    'submit_papers': 'search', 'submit_draft': 'read', 'get_claims': 'review', 'submit_reviews': 'review',
}
VISIBLE_TOOLS = set(TOOL_STAGES) | {'read_paper', 'read_paper_chunk', 'read_evidence', 'search_memory', 'delegate_task'}
HARNESS_LIMITS = {'max_search_requests': 'search_requests', 'max_metadata_requests': 'metadata_requests',
                  'max_pdfs': 'pdf_downloads'}
BUDGET_OPTIONS = {'max_search_requests': '--max-search-requests',
                  'max_metadata_requests': '--max-metadata-requests', 'max_pdfs': '--max-pdfs'}
STATIC = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/workbench.css': ('workbench.css', 'text/css; charset=utf-8'),
    '/workbench.js': ('workbench.js', 'text/javascript; charset=utf-8'),
}
PAGE_CSP = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; "
            "img-src 'self'; frame-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
# A served PDF is opened by the browser's own viewer, which a restrictive document CSP can break.
PDF_CSP = "frame-ancestors 'self'"
MODEL_KEYS = ('DEEPSEEK_API_KEY', 'OPENAI_API_KEY', 'OPENAI_BASE_URL', 'OPENAI_MODEL', 'OPENAI_TIMEOUT_SECONDS', 'OPENAI_MAX_RETRIES',
              'OPENAI_REPORT_FORMAT', 'RESEARCH_VISION_MODEL', 'RESEARCH_VISION_BASE_URL', 'RESEARCH_PDF_PROXY')
FAILURE_PREFIXES = ('Deep research failed:', 'Research failed:')
HTTP_HINTS = {
    400: '模型服务拒绝了请求格式（HTTP 400）。请检查 OPENAI_REPORT_FORMAT、OPENAI_EXTRA_BODY，并在「模型设置」中测试连接。',
    401: 'API 密钥无效或已过期（HTTP 401）。请检查 .env 中的 OPENAI_API_KEY。',
    403: '模型服务拒绝访问（HTTP 403）。请确认账户权限、余额及所选模型是否已开通。',
    404: '模型或接口地址不存在（HTTP 404）。请检查 OPENAI_MODEL 与 OPENAI_BASE_URL（兼容接口通常以 /v1 结尾）。',
    413: '单次请求内容过长（HTTP 413）。可减少导入论文或换用上下文更长的模型。',
    422: '模型服务无法处理请求参数（HTTP 422）。请检查 OPENAI_EXTRA_BODY 与 OPENAI_REPORT_FORMAT。',
    429: '模型服务限流或额度不足（HTTP 429），自动重试后仍失败。请稍后从断点继续，或检查账户额度。',
}


def _start_options(data):
    fields = {'mode', 'task', 'retrieval', 'memory', 'tables', 'figures', 'paper_ids',
              'local_only', 'conversation_id', *BUDGET_OPTIONS}
    if not isinstance(data, dict) or data.keys() - fields:
        raise ValueError('提交内容格式有误。')
    mode, task = data.get('mode', 'live'), data.get('task', '')
    retrieval, memory = data.get('retrieval', 'bm25'), data.get('memory', False)
    tables, figures = data.get('tables', False), data.get('figures', False)
    if (mode != 'live' or retrieval not in ('bm25', 'hybrid')
            or type(memory) is not bool or type(tables) is not bool or type(figures) is not bool):
        raise ValueError('请选择有效的调研设置。')
    if not isinstance(task, str) or len(task) > 1500 or '\x00' in task:
        raise ValueError('研究问题须在 1500 字以内。')
    if not task.strip():
        raise ValueError('请输入研究问题。')
    limits = {name: data[name] for name in BUDGET_OPTIONS if name in data}
    if any(type(value) is not int or value < 0 for value in limits.values()):
        raise ValueError('调研预算须为非负整数。')
    documents, local_only, conversation = (data.get(name) for name in ('paper_ids', 'local_only', 'conversation_id'))
    if documents is not None and (not isinstance(documents, list) or len(documents) > 24
                                  or any(not isinstance(item, str) or not LOCAL_ID.fullmatch(item) for item in documents)
                                  or len(set(documents)) != len(documents)):
        raise ValueError('请选择有效且互不重复的导入论文，每轮最多 24 篇。')
    if local_only is not None and type(local_only) is not bool:
        raise ValueError('请选择有效的论文检索范围。')
    if conversation is not None and (not isinstance(conversation, str) or not CONVERSATION_ID.fullmatch(conversation)):
        raise ValueError('会话编号格式有误。')
    return task.strip(), retrieval, memory, limits, tables, figures, documents, local_only, conversation


def _failure_hint(line):
    lower = line.casefold()
    if 'set openai_api_key' in lower or 'set openai_model' in lower:
        return '尚未配置文本模型。请在项目 .env 中填写 OPENAI_API_KEY 和 OPENAI_MODEL。'
    if 'openai_max_retries' in lower or 'openai_timeout_seconds' in lower or 'openai_extra_body' in lower:
        return '.env 中的模型参数格式有误：' + sanitize_error_text(line.split(':', 1)[-1], 160)
    if 'no module named' in lower or 'requirements-mcp.txt' in lower:
        return '当前 Python 环境缺少依赖。请检查 Conda 环境和 requirements-research.txt。'
    if 'requirements-retrieval.txt' in lower or 'unable to load' in lower:
        return '混合检索的 BGE 权重或依赖加载失败。请安装 requirements-retrieval.txt 并检查本地模型路径。'
    if 'research_vision_model' in lower:
        return '读图需要在 .env 中配置 RESEARCH_VISION_MODEL。可运行 python main.py --probe-vision test.png 检查。'
    if 'chat completions request timed out' in lower:
        return '文本模型请求超时，自动重试后仍失败。可在「模型设置」中测试连接，或调大 OPENAI_TIMEOUT_SECONDS。'
    if 'could not connect to the model api' in lower:
        return '无法连接文本模型 API。请检查 OPENAI_BASE_URL、代理和当前网络。'
    if status := re.search(r'model api returned http ([1-5][0-9]{2})', lower):
        code = int(status[1])
        if code in HTTP_HINTS:
            return HTTP_HINTS[code]
        if code >= 500:
            return f'模型服务暂时不可用（HTTP {code}），自动重试后仍失败。可稍后从断点继续。'
        return f'文本模型返回 HTTP {code}。可在「模型设置」中测试连接。'
    if 'expected arxiv search schema' in lower or 'mcp' in lower and ('connection closed' in lower or 'timed out' in lower):
        return 'arXiv MCP 启动或握手失败。可运行 python main.py --probe-mcp "id:2310.08560" 验证。'
    if 'pdf_dns' in lower or 'pdf host could not be resolved' in lower:
        return 'PDF 下载地址无法解析。如需代理，请在 .env 中设置 RESEARCH_PDF_PROXY。'
    return None


def _failure_detail(line):
    for prefix in FAILURE_PREFIXES:
        if line.startswith(prefix):
            return sanitize_error_text(line[len(prefix):], 400)
    return None


def _trace_page(events, after):
    following = [row for row in events if row.get('sequence', 0) > after]
    page = following[:TRACE_PAGE_SIZE]
    return {'events': page, 'cursor': page[-1]['sequence'] if page else after,
            'more': len(following) > TRACE_PAGE_SIZE}


def _limitations(markdown):
    lines, inside = [], False
    for line in markdown.splitlines():
        if line.startswith('## '):
            inside = line.strip() == '## 局限与待核实事项'
            continue
        if inside and line.startswith('- '):
            lines.append(line[2:].strip())
    return lines


def _https(url):
    try:
        part = urlsplit(url or '')
        return url if part.scheme == 'https' and part.hostname and part.username is None else None
    except ValueError:
        return None


def _env_values():
    try:
        from dotenv import dotenv_values

        file_values = dotenv_values(PROJECT / '.env') if (PROJECT / '.env').is_file() else {}
    except (ImportError, OSError, ValueError):
        file_values = {}
    return {key: (os.environ.get(key) or file_values.get(key) or '').strip() for key in MODEL_KEYS}


def model_summary():
    """Describe the configured model without revealing credentials."""
    values = _env_values()
    base = values['OPENAI_BASE_URL'] or 'https://api.openai.com/v1'
    try:
        host = urlsplit(base).hostname or base
    except ValueError:
        host = '格式有误'
    return {'configured': bool(values['OPENAI_API_KEY'] and values['OPENAI_MODEL']),
            'model': values['OPENAI_MODEL'] or None, 'api_host': host, 'key_set': bool(values['OPENAI_API_KEY']),
            'report_format': values['OPENAI_REPORT_FORMAT'] or 'prompt',
            'timeout_seconds': values['OPENAI_TIMEOUT_SECONDS'] or '60',
            'max_retries': values['OPENAI_MAX_RETRIES'] or '2',
            'vision_model': values['RESEARCH_VISION_MODEL'] or None,
            'pdf_proxy': bool(values['RESEARCH_PDF_PROXY']), 'env_file': (PROJECT / '.env').is_file()}


class Workbench:
    def __init__(self, root, *, engine='legacy'):
        self.engine = engine
        self.root = Path(root).resolve()
        self.reports_root = self.root / 'reports'
        self.sessions_root = self.root / 'workbench-sessions'
        self.workspace = ResearchWorkspace(self.root)
        self._lock = Lock()
        self._probe_lock = Lock()
        self._process = None
        self._job = None
        self._roles = {}
        self._activity = deque(maxlen=35)
        self._trace = []
        self._trace_file = None
        try:
            self.workspace.recover_interrupted(self.sessions_root, self.reports_root)
        except sqlite3.Error:
            pass

    # Job lifecycle -----------------------------------------------------------------------------------------------

    def start(self, data):
        task, retrieval, memory, limits, tables, figures, papers, local_only, conversation = _start_options(data)
        with self._lock:
            if self._process is not None:
                raise RuntimeError('已有一项调研正在运行。')
            identity = uuid4().hex
            inputs, papers = self.workspace.prepare(task, papers, local_only, conversation, self.reports_root)
            input_path = self.sessions_root / f'{identity}.input.json'
            input_path.parent.mkdir(parents=True, exist_ok=True)
            input_path.write_text(inputs.model_dump_json(), encoding='utf-8')
            command = self._command(identity, task, retrieval, memory, limits, tables=tables, figures=figures,
                                    workspace_input=input_path)
            self.workspace.start_turn(identity, inputs, task, papers)
            job = {'id': identity, 'status': 'running', 'task': preview(task), 'phase': 'plan',
                   'conversation_id': inputs.conversation_id, 'local_only': inputs.local_only,
                   'reached': ['plan'], 'report_id': None, 'report_status': None, 'model_calls': 0,
                   'error': None, 'error_detail': None, 'attempt': 1, 'resumable': False,
                   'started_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
            return self._spawn(job, command, [])

    def resume(self, job_id):
        if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
            raise ValueError('任务编号格式有误。')
        with self._lock:
            if self._process is not None:
                raise RuntimeError('已有一项调研正在运行。')
            turn = self.workspace.turn(job_id)
            if turn is None:
                raise ValueError('没有找到这一轮调研。')
            if turn['status'] not in ('failed', 'interrupted'):
                raise ValueError('只有失败或中断的调研可以从断点继续。')
            checkpoint = self.sessions_root / f'{job_id}.sqlite'
            snapshot = self._checkpoint(job_id)
            if snapshot is None:
                raise ValueError('这一轮在建立断点前就已停止，请修正设置后重新提问。')
            events = list((snapshot.get('subagents') or {}).get('events') or [])
            archived = sorted(self.sessions_root.glob(f'{job_id}.attempt-*.jsonl'))
            attempt = len(archived) + 2
            current = self.sessions_root / f'{job_id}.trace.jsonl'
            if current.is_file() and not current.is_symlink():
                # Keep the failed attempt's steps; the resumed run restarts numbering from the checkpoint.
                current.replace(self.sessions_root / f'{job_id}.attempt-{attempt - 1}.jsonl')
            self.workspace.restart_turn(job_id)
            job = {'id': job_id, 'status': 'running', 'task': preview(turn['question']), 'phase': 'plan',
                   'conversation_id': turn['conversation_id'], 'local_only': bool(turn['local_only']),
                   'reached': ['plan'], 'report_id': None, 'report_status': None, 'model_calls': 0,
                   'error': None, 'error_detail': None, 'attempt': attempt, 'resumable': False,
                   'started_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
            return self._spawn(job, self._resume_command(checkpoint), events)

    def _spawn(self, job, command, prior_events):
        """Start the worker with the lock held. Prior events come from a checkpoint being resumed."""
        env = os.environ | {'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1'}
        self._job = job
        self._roles = {}
        self._activity.clear()
        self._trace = []
        self._open_trace(job['id'], prior_events)
        for event in prior_events:
            self._on_progress(event, record=False)
        try:
            process = subprocess.Popen(command, cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                       encoding='utf-8', errors='replace')
        except OSError:
            self._close_trace()
            self._job.update(status='failed', error='无法启动调研进程。')
            self.workspace.finish_turn(job['id'], 'failed', None, '无法启动调研进程。')
            raise
        self._process = process
        Thread(target=self._monitor, args=(process,), daemon=True).start()
        return self._job | {'reached': self._job['reached'].copy()}

    def _command(self, identity, task, retrieval, memory, limits, *, tables=False, figures=False, workspace_input=None):
        if self.engine == 'harness':
            settings = {'workspace_root': str(self.root), 'workspace_input': str(workspace_input),
                        'task': task, 'mode': retrieval, 'tables': tables, 'figures': figures, 'memory': memory,
                        'limits': {HARNESS_LIMITS[name]: value for name, value in limits.items()}}
            path = self.sessions_root / f'{identity}.harness-input.json'
            path.write_text(json.dumps(settings, ensure_ascii=False), encoding='utf-8')
            return [sys.executable, '-m', 'research.deep.dsh_workflow',
                    '--checkpoint', str(self.sessions_root / f'{identity}.sqlite'), '--settings', str(path)]
        command = [sys.executable, str(PROJECT / 'main.py'), '--json-progress', '--enable-claim-review',
                   '--output', str(self.reports_root), '--document-root', str(self.root / 'documents'),
                   '--session', str(self.sessions_root / f'{identity}.sqlite')]
        command += ['--provider', 'openai', '--deep-research', '--paper-sources', ARXIV_MCP_SOURCE]
        if memory:
            command += ['--enable-memory', '--memory-db', str(self.root / 'memory' / 'research.sqlite')]
        if tables:
            command.append('--enable-table-reading')
        if figures:
            command.append('--enable-figure-reading')
        if retrieval == 'hybrid':
            command += ['--retrieval-mode', 'hybrid', '--retrieval-rerank']
        for name, value in limits.items():
            command.extend((BUDGET_OPTIONS[name], str(value)))
        if workspace_input is not None:
            command += ['--workspace-input', str(workspace_input)]
        return [*command, '--', task]

    def _resume_command(self, checkpoint):
        if (self._checkpoint(checkpoint.stem) or {}).get('engine') == 'deepseek-harness':
            return [sys.executable, '-m', 'research.deep.dsh_workflow', '--checkpoint', str(checkpoint)]
        return [sys.executable, str(PROJECT / 'main.py'), '--resume', str(checkpoint), '--json-progress']

    def _checkpoint(self, job_id):
        path = self.sessions_root / f'{job_id}.sqlite'
        if not path.is_file() or path.is_symlink():
            return None
        try:
            with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
                row = db.execute('SELECT snapshot FROM checkpoint WHERE id = 1').fetchone()
            snapshot = json.loads(row[0]) if row else None
        except (sqlite3.Error, ValueError, OSError):
            return None
        return snapshot if isinstance(snapshot, dict) and snapshot.get('mode') == 'deep' else None

    def _open_trace(self, job_id, prior_events):
        self._close_trace()
        path = self.sessions_root / f'{job_id}.trace.jsonl'
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._trace_file = path.open('w', encoding='utf-8')
            for event in prior_events:
                self._trace_file.write(json.dumps(event, ensure_ascii=False) + '\n')
            self._trace_file.flush()
        except OSError:
            self._trace_file = None

    def _close_trace(self):
        if self._trace_file is not None:
            try:
                self._trace_file.close()
            except OSError:
                pass
        self._trace_file = None

    def _record(self, event):
        if self._trace_file is not None:
            try:
                self._trace_file.write(json.dumps(event, ensure_ascii=False) + '\n')
                self._trace_file.flush()
            except OSError:
                self._trace_file = None

    def snapshot(self):
        with self._lock:
            job = self._job | {'reached': self._job['reached'].copy()} if self._job else None
            return {'job': job, 'events': list(self._activity)}

    # Trace and report reading ------------------------------------------------------------------------------------

    def trace(self, run, after, job=None):
        if job is not None:
            return self._job_trace(job, after)
        if run is None:
            with self._lock:
                current = self._job
                return {'id': current['id'] if current else None, 'attempt': current['attempt'] if current else None,
                        **_trace_page(self._trace, after)}
        if not RUN_ID.fullmatch(run):
            return None
        folder = self.reports_root / run
        if folder.is_symlink() or not folder.is_dir():
            return None
        try:
            events = _read(folder, 'execution_trace.jsonl', [])
            tasks = {entry['task']['task_id']: entry for entry in _read(folder, 'subagent_tasks.json', [])}
            for row in events:
                entry = tasks.get(row.get('actor'))
                if entry and row.get('event') == 'delegated' and 'input' not in row:
                    row['input'] = preview(entry['task'])
                if entry and row.get('event') in ('completed', 'partial', 'failed') and 'output' not in row:
                    row['output'] = preview(entry['result'])
            return {'id': run, **_trace_page(events, after)}
        except (OSError, ValueError, AttributeError, KeyError, TypeError):
            return None

    def attempts(self, job_id):
        """Failure summaries of earlier attempts of a resumed turn."""
        notes = []
        for path in sorted(self.sessions_root.glob(f'{job_id}.attempt-*.jsonl'),
                           key=lambda item: int(item.stem.rsplit('-', 1)[-1]) if item.stem.rsplit('-', 1)[-1].isdigit() else 0):
            try:
                if path.is_symlink() or path.stat().st_size > 20 * 1024 * 1024:
                    continue
                rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
            except (OSError, ValueError):
                continue
            failure = next((row.get('output') or {} for row in reversed(rows) if row.get('event') == 'run_failed'), {})
            steps = [{'actor': row.get('actor'), 'event': row.get('event'), 'error_code': row.get('error_code'),
                      'details': row.get('validation_details') or row.get('error')}
                     for row in rows if row.get('event') in ('failed', 'model_failed')][-6:]
            notes.append({'attempt': int(path.stem.rsplit('-', 1)[-1]), 'message': failure.get('message'),
                          'detail': failure.get('detail'), 'steps': steps, 'events': len(rows)})
        return notes

    def _job_trace(self, job_id, after):
        if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
            return None
        with self._lock:
            if self._job and self._job['id'] == job_id:
                return {'id': job_id, 'attempt': self._job['attempt'], 'attempts': self.attempts(job_id),
                        **_trace_page(self._trace, after)}
        turn = self.workspace.turn(job_id)
        if turn is None:
            return None
        events = []
        path = self.sessions_root / f'{job_id}.trace.jsonl'
        if not path.is_file() and turn['report_id']:
            saved = self.trace(turn['report_id'], after)
            if saved is not None:
                return saved | {'id': job_id, 'attempt': None, 'attempts': self.attempts(job_id)}
        try:
            if path.is_file() and not path.is_symlink() and path.stat().st_size <= 20 * 1024 * 1024:
                events = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
            else:
                events = list(((self._checkpoint(job_id) or {}).get('subagents') or {}).get('events') or [])
        except (OSError, ValueError):
            events = []
        if turn['status'] in ('failed', 'interrupted') and not any(row.get('event') == 'run_failed' for row in events):
            sequence = (events[-1].get('sequence', 0) if events else 0) + 1
            events.append({'sequence': sequence, 'actor': 'main', 'event': 'run_failed',
                           'output': {'message': turn['error'] or '调研未完成。'}})
        return {'id': job_id, 'attempt': None, 'attempts': self.attempts(job_id), **_trace_page(events, after)}

    def report(self, run):
        """Structured report for in-page reading, with per-evidence source links."""
        if not isinstance(run, str) or not RUN_ID.fullmatch(run):
            return None
        folder = self.reports_root / run
        if folder.is_symlink() or not folder.is_dir():
            return None
        try:
            markdown = _read(folder, 'report.md')
            if not markdown:
                return None
            data = _read(folder, 'evidence.json', {})
            claims = _read(folder, 'claims.json', [])
            reviews = {row['claim_id']: row for row in _read(folder, 'claim_reviews.json', [])}
            tasks = _read(folder, 'subagent_tasks.json', [])
            usage = _read(folder, 'usage.json', {}).get('total', {})
        except (OSError, ValueError):
            return None
        records, papers, documents = data.get('records', {}), data.get('papers', {}), data.get('documents', {})
        cited = [eid for eid in data.get('cited_evidence_ids', []) if eid in records]

        def evidence(eid):
            item = records[eid]
            pid = item['paper_id']
            page = item.get('page_number')
            row = {'id': eid, 'paper_id': pid, 'type': item['evidence_type'], 'page': page,
                   'section': item.get('section'), 'quote': item['quote'], 'version_id': item['version_id'],
                   'chunk_id': item.get('chunk_id'), 'cited': eid in cited, 'source_url': None}
            if page and pid in documents:
                if LOCAL_ID.fullmatch(item['version_id']):
                    row['source_url'] = f"/api/document?id={quote(item['version_id'], safe='')}#page={page}"
                else:
                    row['source_url'] = f'/api/source?run={run}&paper={pid}#page={page}'
            if item['evidence_type'] == 'table':
                cell = item.get('table_source') or {}
                row['table'] = {key: cell.get(key) for key in ('table_number', 'row', 'column', 'caption')}
            if item['evidence_type'] == 'figure':
                source = item.get('figure_source') or {}
                observation = source.get('observation') or {}
                row['figure'] = {'label': observation.get('figure_label') or source.get('target_label') or '未编号图',
                                 'scope': source.get('scope')}
                if (folder / f'figure-{eid}.png').is_file():
                    row['figure']['image_url'] = f'/reports?run={run}&asset=figure-{eid}.png'
                if (folder / f'figure-{eid}.mmd').is_file():
                    row['figure']['mermaid_url'] = f'/reports?run={run}&asset=figure-{eid}.mmd'
            return row

        def claim(item):
            review = reviews.get(item['claim_id'], {})
            return {'id': item['claim_id'], 'statement': item['statement'], 'type': item['claim_type'],
                    'topic': item.get('topic'), 'evidence_ids': [eid for eid in item.get('evidence_ids', []) if eid in records],
                    'verdict': review.get('verdict') or item.get('review_verdict'), 'reason': review.get('reason'),
                    'original_statement': item.get('original_statement')}

        published = [item for item in claims if item.get('published')]
        sections = [{'name': name, 'topics': [{'topic': topic, 'claims': [claim(item) for item in group]}
                                             for topic, group in topics.items()]}
                    for name, topics in research_claim_sections(published)]
        cited_papers = data.get('cited_ids', [])
        paper_rows = []
        for pid in dict.fromkeys([*cited_papers, *data.get('conversation_papers', [])]):
            record = papers.get(pid)
            if not record:
                continue
            pages = sorted({records[eid].get('page_number') for eid in cited
                            if records[eid]['paper_id'] == pid and records[eid].get('page_number')})
            source = None
            if pid in documents:
                source = (f"/api/document?id={quote(record['version_id'], safe='')}"
                          if LOCAL_ID.fullmatch(record['version_id']) else f'/api/source?run={run}&paper={pid}')
            paper_rows.append({'paper_id': pid, 'title': record.get('title') or pid, 'authors': record.get('authors', [])[:6],
                               'year': (record.get('published') or '')[:4] or None, 'venue': record.get('venue'),
                               'landing_url': _https(record.get('landing_url')), 'local': bool(LOCAL_ID.fullmatch(record['version_id'])),
                               'cited': pid in cited_papers, 'pages': pages, 'source_url': source})
        title = markdown.splitlines()[0].removeprefix('# ').strip()
        return {
            'id': run, 'title': title, 'task': data.get('task', ''), 'status': data.get('status', 'saved'),
            'conversation_id': data.get('conversation_id'),
            'metrics': {'citations': len(cited), 'evidence': len(records), 'subtasks': len(tasks),
                        'model_calls': usage.get('model_calls', 0), 'papers': len(cited_papers)},
            'sections': sections, 'withheld': [claim(item) for item in claims if not item.get('published')],
            'limitations': _limitations(markdown),
            'evidence': {eid: evidence(eid) for eid in [*cited, *(eid for eid in records if eid not in cited)]},
            'papers': paper_rows,
            'queries': [{'source': row.get('source'), 'query': row.get('query'),
                         'effective_query': row.get('effective_query'), 'status': row.get('status'),
                         'hits': len(row.get('paper_ids', []))} for row in data.get('queries', [])],
            'report_url': f'/reports?run={run}',
        }

    def source_pdf(self, run, paper):
        """Serve the exact, hash-verified PDF version that a saved report cites."""
        if not isinstance(run, str) or not RUN_ID.fullmatch(run) or not isinstance(paper, str) or not PAPER_REF.fullmatch(paper):
            return None
        folder = self.reports_root / run
        if folder.is_symlink() or not folder.is_dir():
            return None
        try:
            data = _read(folder, 'evidence.json', {})
            metadata = data.get('documents', {}).get(paper)
            if not isinstance(metadata, dict):
                return None
            raw = self.workspace.documents.read_pdf(metadata)
        except (OSError, ValueError, KeyError, TypeError):
            return None
        title = (data.get('papers', {}).get(paper) or {}).get('title') or paper
        return raw, title

    def reports(self):
        if not self.reports_root.is_dir():
            return []
        reports = []
        conversations = self.workspace.report_conversations()
        for folder in self.reports_root.iterdir():
            if not RUN_ID.fullmatch(folder.name) or folder.is_symlink() or not folder.is_dir():
                continue
            try:
                markdown = _read(folder, 'report.md')
                if not markdown:
                    continue
                evidence = _read(folder, 'evidence.json', {})
                date = folder.stat().st_mtime
                reports.append({'id': folder.name, 'title': markdown.splitlines()[0].removeprefix('# ').strip(),
                                'conversation_id': conversations.get(folder.name) or evidence.get('conversation_id'),
                                'task': evidence.get('task', ''), 'status': evidence.get('status', 'saved'),
                                'citations': len(evidence.get('cited_evidence_ids', [])),
                                'time': datetime.fromtimestamp(date, timezone.utc).isoformat()})
            except (OSError, ValueError, AttributeError, TypeError):
                continue
        return sorted(reports, key=lambda item: item['time'], reverse=True)

    def conversation(self, identity):
        turns = self.workspace.conversation(identity)
        if not turns:
            return None
        for turn in turns:
            turn['resumable'] = (turn['status'] in ('failed', 'interrupted')
                                 and (self.sessions_root / f"{turn['job_id']}.sqlite").is_file())
        try:
            context = self.workspace.context_papers(identity, self.reports_root)
        except (OSError, ValueError, sqlite3.Error):
            context = []
        return {'id': identity, 'turns': turns, 'context_papers': context}

    replay = False

    def model_info(self):
        info = model_summary() | {'replay': self.replay}
        if self.engine == 'harness':
            info.update(engine='DeepSeek Harness', report_format='工具结构化提交')
            if _env_values()['DEEPSEEK_API_KEY']:
                info.update(configured=True, key_set=True, model='deepseek-flash', api_host='api.deepseek.com')
        return info

    def probe_model(self):
        if not self._probe_lock.acquire(blocking=False):
            raise RuntimeError('正在测试模型连接。')
        try:
            env = os.environ | {'PYTHONIOENCODING': 'utf-8'}
            try:
                command = ([sys.executable, '-m', 'research.deep.dsh_workflow', '--probe']
                           if self.engine == 'harness' else [sys.executable, str(PROJECT / 'main.py'), '--probe-model'])
                completed = subprocess.run(command, cwd=PROJECT,
                                           env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                           encoding='utf-8', errors='replace', timeout=180)
            except subprocess.TimeoutExpired:
                return {'ok': False, 'message': '测试超过 180 秒仍未返回。', 'hint': _failure_hint('chat completions request timed out')}
            output = [line.strip() for line in (completed.stdout + '\n' + completed.stderr).splitlines() if line.strip()]
            if completed.returncode == 0:
                return {'ok': True, 'message': output[-1] if output else '模型可用。', 'hint': None}
            detail = next((_failure_detail(line) for line in reversed(output) if _failure_detail(line)), None)
            hint = next((_failure_hint(line) for line in reversed(output) if _failure_hint(line)), None)
            return {'ok': False, 'message': detail or (sanitize_error_text(output[-1], 300) if output else '测试失败。'),
                    'hint': hint}
        finally:
            self._probe_lock.release()

    # Progress handling -------------------------------------------------------------------------------------------

    def _on_progress(self, event, record=True):
        if record:
            self._record(event)
        self._trace.append(event)
        roles = self._roles
        name, actor = event.get('event'), event.get('actor')
        if name == 'delegated' and event.get('agent_type') in STAGE:
            role = roles[actor] = event['agent_type']
            self._advance(STAGE[role])
            self._activity.append({'action': 'delegated', 'role': role})
        elif name in ('completed', 'partial', 'failed') and actor in roles:
            self._activity.append({'action': name, 'role': roles[actor]})
        elif name == 'model_request':
            self._job['model_calls'] += 1
        elif name == 'fallback_review_started':
            self._advance('review')
            self._job['model_calls'] += 1
        elif name == 'report_prepared':
            self._job['report_status'] = event.get('status')
        elif name == 'tool_result':
            tool = event.get('tool')
            if tool in VISIBLE_TOOLS:
                role = roles.get(actor, 'main')
                if event.get('ok'):
                    self._advance(STAGE.get(role, TOOL_STAGES.get(tool, self._job['phase'])))
                self._activity.append({'action': 'tool', 'role': role, 'tool': tool, 'ok': bool(event.get('ok'))})

    def _advance(self, phase):
        self._job['phase'] = phase
        if phase not in self._job['reached']:
            self._job['reached'] = [*self._job['reached'], phase]

    def _monitor(self, process):
        report_id = None
        error = None
        detail = None
        last_line = None
        with process.stdout as output:
            for raw in output:
                line = raw.rstrip()
                if line.startswith(PROGRESS_PREFIX):
                    try:
                        event = json.loads(line[len(PROGRESS_PREFIX):])
                        if isinstance(event, dict):
                            with self._lock:
                                self._on_progress(event)
                    except json.JSONDecodeError:
                        continue
                elif line.startswith('Report: '):
                    path = Path(line.removeprefix('Report: ')).resolve()
                    if (path.name == 'report.md' and path.is_file() and path.parent.parent == self.reports_root
                            and RUN_ID.fullmatch(path.parent.name)):
                        report_id = path.parent.name
                elif line.strip():
                    error = _failure_hint(line) or error
                    detail = _failure_detail(line) or detail
                    if not line.startswith(('Evidence: ', 'Claims: ')):
                        last_line = line
        code = process.wait()
        with self._lock:
            succeeded = code == 0 and report_id is not None
            if not succeeded and detail is None and last_line:
                detail = sanitize_error_text(last_line, 400)
            message = None if succeeded else (error or f'调研进程异常退出（状态码 {code}）。')
            self._job.update(status='completed' if succeeded else 'failed', report_id=report_id,
                             error=message, error_detail=None if succeeded else detail)
            if succeeded:
                self._advance('report')
                try:
                    usage = _read(self.reports_root / report_id, 'usage.json', {})
                    self._job['model_calls'] = usage.get('total', {}).get('model_calls', self._job['model_calls'])
                except (OSError, ValueError, AttributeError):
                    pass
            else:
                sequence = self._trace[-1]['sequence'] + 1 if self._trace else 1
                failure = {'sequence': sequence, 'actor': 'main', 'event': 'run_failed',
                           'output': {'message': message, **({'detail': detail} if detail else {}), 'exit_code': code}}
                self._trace.append(failure)
                self._record(failure)
            self._close_trace()
            stored = message if not detail or not message else f'{message}\n{detail}'
            try:
                self.workspace.finish_turn(self._job['id'], self._job['status'], report_id, stored)
            except sqlite3.Error:
                self._job['error'] = '会话记录无法写入 SQLite。'
            self._job['resumable'] = not succeeded and (self.sessions_root / f"{self._job['id']}.sqlite").is_file()
            self._process = None

    def close(self):
        with self._lock:
            process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def make_server(workbench, port=8767):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            if os.environ.get('RESEARCH_WORKBENCH_LOG'):
                super().log_message(format, *args)

        def _send(self, status, body, content_type, *, csp=PAGE_CSP, headers=None):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy', csp)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, value):
            self._send(status, json.dumps(value, ensure_ascii=False).encode('utf-8'),
                       'application/json; charset=utf-8')

        def _pdf(self, raw, title):
            name = re.sub(r'[^\w\-. ]+', '_', title).strip()[:80] or 'paper'
            disposition = f"inline; filename=\"paper.pdf\"; filename*=UTF-8''{quote(name + '.pdf')}"
            return self._send(HTTPStatus.OK, raw, 'application/pdf', csp=PDF_CSP,
                              headers={'Content-Disposition': disposition})

        def _valid_host(self):
            port = self.server.server_port
            return self.headers.get('Host') in {f'127.0.0.1:{port}', f'localhost:{port}'}

        def _body(self, limit=20000):
            if self.headers.get_content_type() != 'application/json':
                raise TypeError
            length = int(self.headers.get('Content-Length', ''))
            if not 0 < length <= limit:
                raise ValueError('请求内容超出允许范围。')
            return json.loads(self.rfile.read(length))

        def do_GET(self):
            if not self._valid_host():
                return self.send_error(HTTPStatus.FORBIDDEN)
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            if url.path in STATIC:
                name, content_type = STATIC[url.path]
                return self._send(HTTPStatus.OK, (ASSETS / name).read_bytes(), content_type)
            if url.path == '/favicon.ico':
                return self._send(HTTPStatus.NO_CONTENT, b'', 'image/x-icon')
            if url.path == '/api/state':
                return self._json(HTTPStatus.OK, workbench.snapshot())
            if url.path == '/api/reports':
                return self._json(HTTPStatus.OK, workbench.reports())
            if url.path == '/api/report':
                report = workbench.report(query.get('run', [''])[0])
                if report is None:
                    return self._json(HTTPStatus.NOT_FOUND, {'error': '没有找到这份报告。'})
                return self._json(HTTPStatus.OK, report)
            if url.path == '/api/model':
                return self._json(HTTPStatus.OK, workbench.model_info())
            if url.path == '/api/documents':
                return self._json(HTTPStatus.OK, workbench.workspace.imports())
            if url.path == '/api/document':
                identity = query.get('id', [''])[0]
                try:
                    pdf = workbench.workspace.pdf(identity)
                    record = workbench.workspace._import(identity) if pdf is not None else None
                except (OSError, ValueError):
                    pdf, record = None, None
                if pdf is not None:
                    return self._pdf(pdf, record.paper.title if record else 'paper')
                return self.send_error(HTTPStatus.NOT_FOUND)
            if url.path == '/api/source':
                found = workbench.source_pdf(query.get('run', [''])[0], query.get('paper', [''])[0])
                if found is None:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                return self._pdf(*found)
            if url.path == '/api/conversation':
                result = workbench.conversation(query.get('id', [''])[0])
                if result:
                    return self._json(HTTPStatus.OK, result)
                return self._json(HTTPStatus.NOT_FOUND, {'error': '没有找到这个会话。'})
            if url.path == '/api/trace':
                try:
                    after = int(query.get('after', ['0'])[0])
                    if after < 0:
                        raise ValueError
                except ValueError:
                    return self._json(HTTPStatus.BAD_REQUEST, {'error': '流程游标格式有误。'})
                trace = workbench.trace(query.get('run', [None])[0], after, job=query.get('job', [None])[0])
                if trace is not None:
                    return self._json(HTTPStatus.OK, trace)
                return self._json(HTTPStatus.NOT_FOUND, {'error': '没有找到执行记录。'})
            if url.path == '/reports':
                run, asset = (query.get(key, [None])[0] for key in ('run', 'asset'))
                if asset:
                    figure = read_figure_asset(workbench.reports_root, run, asset)
                    if figure is None:
                        return self.send_error(HTTPStatus.NOT_FOUND)
                    return self._send(HTTPStatus.OK, *figure)
                if run is None or RUN_ID.fullmatch(run):
                    page = render(workbench.reports_root, run, route='/reports')
                    if page is not None:
                        return self._send(HTTPStatus.OK, page.encode('utf-8'), 'text/html; charset=utf-8')
            return self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            origin = 'http://' + self.headers.get('Host', '')
            if not self._valid_host() or self.headers.get('Origin') != origin:
                return self.send_error(HTTPStatus.FORBIDDEN)
            url = urlsplit(self.path)
            if url.path == '/api/documents':
                if self.headers.get_content_type() != 'application/pdf':
                    return self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {'error': '请选择 PDF 文件。'})
                try:
                    length = int(self.headers.get('Content-Length', ''))
                    if not 0 < length <= PDF_MAX:
                        raise ValueError('单份 PDF 的大小必须在 25 MiB 以内。')
                    name = parse_qs(url.query).get('name', [''])[0]
                    raw = self.rfile.read(length)
                    if len(raw) != length:
                        raise ValueError('PDF 文件传输未完成。')
                    document = workbench.workspace.import_pdf(name, raw)
                except ToolExecutionError as exc:
                    messages = {'PDF_FORMAT': '这不是有效的 PDF 文件。', 'PDF_SIZE': '单份 PDF 的大小必须在 25 MiB 以内。',
                                'PDF_PARSE_TIMEOUT': 'PDF 解析超时，可能页数过多或文件损坏。'}
                    text = str(exc)
                    if exc.code == 'PDF_PARSE_FAILED':
                        text = {'Encrypted PDF': 'PDF 已加密，请先解除密码保护。',
                                'PDF exceeds the remaining page budget': 'PDF 超过 100 页上限。',
                                'No usable PDF text layer; the paper may be scanned': 'PDF 没有可用文字层，可能是扫描件，请先做 OCR。'
                                }.get(text, 'PDF 无法解析，文件可能损坏。')
                    return self._json(HTTPStatus.BAD_REQUEST, {'error': messages.get(exc.code, text)})
                except ValueError as exc:
                    return self._json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
                except OSError:
                    return self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {'error': '读写本地 PDF 失败。'})
                return self._json(HTTPStatus.CREATED, document)
            if url.path == '/api/model/probe':
                try:
                    return self._json(HTTPStatus.OK, workbench.probe_model())
                except RuntimeError as exc:
                    return self._json(HTTPStatus.CONFLICT, {'error': str(exc)})
            if url.path not in ('/api/jobs', '/api/jobs/resume'):
                return self.send_error(HTTPStatus.NOT_FOUND)
            try:
                data = self._body()
                if url.path == '/api/jobs/resume':
                    if not isinstance(data, dict) or set(data) != {'job_id'}:
                        raise ValueError('提交内容格式有误。')
                    job = workbench.resume(data['job_id'])
                else:
                    job = workbench.start(data)
            except TypeError:
                return self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            except (json.JSONDecodeError, UnicodeError):
                return self._json(HTTPStatus.BAD_REQUEST, {'error': '请求内容格式有误。'})
            except ValueError as exc:
                return self._json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
            except RuntimeError as exc:
                return self._json(HTTPStatus.CONFLICT, {'error': str(exc)})
            except OSError:
                return self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {'error': '无法启动调研进程。'})
            return self._json(HTTPStatus.ACCEPTED, job)

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def serve_workbench(app, port, *, open_browser=False):
    try:
        with make_server(app, port) as server:
            url = f'http://127.0.0.1:{server.server_port}'
            label = '（离线回放）' if app.replay else ''
            print(f'ResearchAgent Workbench{label}: {url}', flush=True)
            if app.replay:
                print('论文与模型回复均为合成回放，无需模型 API。', flush=True)
            print('按 Ctrl+C 停止工作台。', flush=True)
            if open_browser:
                Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--data-root', type=Path, default=Path('workspace'))
    parser.add_argument('--open-browser', action='store_true', help='Open the local workbench in the default browser')
    parser.add_argument('--engine', choices=('harness', 'legacy'), default='harness')
    args = parser.parse_args()
    serve_workbench(Workbench(args.data_root, engine=args.engine), args.port, open_browser=args.open_browser)


if __name__ == '__main__':
    main()
