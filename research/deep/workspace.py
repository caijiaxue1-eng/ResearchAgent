"""Imported papers and conversation turns for the local research workbench."""
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .documents import DocumentStore, check_pdf, digest, parse_pdf, parser_version
from .providers import PaperRecord


LOCAL_ID = re.compile(r'local:[0-9a-f]{64}')
CONVERSATION_ID = re.compile(r'chat-[0-9a-f]{32}')
REPORT_ID = re.compile(r'session-[0-9a-f]{32}')
JOB_ID = re.compile(r'[0-9a-f]{32}')
DIGITS = {word: index for index, word in enumerate('一 二 三 四 五 六 七 八 九'.split(), 1)} | {'两': 2}
_CN = r'[一二两三四五六七八九十]{1,3}'
# "第二篇", "第 2 份", "第三个论文", "第十二篇文献"; "第二个实验" is not a paper reference.
ORDINAL = re.compile(rf'第\s*([0-9]{{1,2}}|{_CN})\s*(?:篇|份|(?:个|项)?\s*(?=论文|文献|文章|研究|工作))')
LAST = re.compile(r'最后(?:一|那)?\s*篇|最后一份|\blast\s+(?:paper|article|study|document)\b', re.I)
ENGLISH_ORDINALS = {word: index for index, word in enumerate(
    'first second third fourth fifth sixth seventh eighth ninth tenth'.split(), 1)}
ENGLISH = re.compile(r'\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|([0-9]{1,2})(?:st|nd|rd|th))'
                     r'\s+(?:paper|article|study|document)\b|\b(?:paper|article|document)\s*#?\s*([0-9]{1,2})\b', re.I)
# Previous-report paper labels. "P300" or "P3 振幅" (EEG components) must not count, so a label needs
# brackets or an adjacent paper word.
LABEL = re.compile(r'[\[［]\s*P([0-9]{1,2})\s*[\]］]|(?:论文|文献|文章|paper)\s*P([0-9]{1,2})(?![0-9A-Za-z])'
                   r'|(?<![0-9A-Za-z])P([0-9]{1,2})\s*(?=这篇|那篇|篇|论文|文献|文章)', re.I)


def chinese_number(text):
    if text.isdecimal():
        return int(text)
    if text == '十':
        return 10
    if '十' in text:
        tens, _, ones = text.partition('十')
        if len(text) > 3 or (tens and tens not in DIGITS) or (ones and ones not in DIGITS):
            return None
        return (DIGITS[tens] if tens else 1) * 10 + (DIGITS[ones] if ones else 0)
    return DIGITS.get(text) if len(text) == 1 else None


def paper_positions(question, count):
    """Return 1-based paper positions referenced in the question, in order of first mention."""
    found = []
    for match in ORDINAL.finditer(question):
        found.append((match.start(), chinese_number(match[1])))
    for match in ENGLISH.finditer(question):
        word, digits, number = match[1], match[2], match[3]
        value = int(number) if number else int(digits) if digits else ENGLISH_ORDINALS[word.casefold()]
        found.append((match.start(), value))
    for match in LAST.finditer(question):
        found.append((match.start(), count if count else 0))
    return list(dict.fromkeys(value for _, value in sorted(found) if value is not None))


def paper_labels(question):
    return list(dict.fromkeys('P' + next(group for group in match.groups() if group) for match in LABEL.finditer(question)))


class PinnedPaper(BaseModel):
    model_config = ConfigDict(extra='forbid')
    paper: PaperRecord
    document: dict | None = None


class WorkspaceInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    conversation_id: str
    local_only: bool
    papers: list[PinnedPaper] = Field(max_length=24)
    previous_questions: list[str] = Field(max_length=3)
    previous_findings: list[str] = Field(default_factory=list, max_length=8)
    focus_versions: list[str] = Field(default_factory=list, max_length=24)
    unresolved_positions: list[int] = Field(default_factory=list, max_length=24)
    # Paper labels used by the previous report in this conversation: {'P7': version_id}.
    previous_labels: dict[str, str] = Field(default_factory=dict, max_length=60)
    unresolved_labels: list[str] = Field(default_factory=list, max_length=24)

    @classmethod
    def read(cls, path):
        if path.stat().st_size > 160 * 1024:
            raise ValueError('会话上下文文件超过允许范围。')
        result = cls.model_validate_json(path.read_bytes())
        if not CONVERSATION_ID.fullmatch(result.conversation_id):
            raise ValueError('会话编号格式有误。')
        if result.local_only and (not result.papers or any(
                not LOCAL_ID.fullmatch(entry.paper.version_id) or entry.document is None for entry in result.papers)):
            raise ValueError('仅导入论文模式需要有效的本地文档。')
        return result


class ResearchWorkspace:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.db = self.root / 'workbench.sqlite'
        directory = self.root / 'documents'
        self.documents = DocumentStore(directory / 'documents.sqlite', directory, 'research')

    def _connect(self):
        self.root.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute('''CREATE TABLE IF NOT EXISTS imports (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, paper TEXT NOT NULL, document TEXT NOT NULL
            )''')
            connection.execute('''CREATE TABLE IF NOT EXISTS turns (
                position INTEGER PRIMARY KEY, job_id TEXT UNIQUE NOT NULL, conversation_id TEXT NOT NULL,
                question TEXT NOT NULL, imports TEXT NOT NULL, local_only INTEGER NOT NULL,
                status TEXT NOT NULL, report_id TEXT, error TEXT
            )''')
            connection.execute('CREATE INDEX IF NOT EXISTS workbench_turns ON turns(conversation_id, position)')
            return connection
        except Exception:
            connection.close()
            raise

    def import_pdf(self, name, raw):
        check_pdf(raw)
        name = name.replace('\\', '/').rsplit('/', 1)[-1].strip() if isinstance(name, str) else ''
        if not name or len(name) > 180 or any(ord(char) < 32 for char in name):
            raise ValueError('请使用有效的 PDF 文件名。')
        identity = 'local:' + digest(raw)
        previous = self._import(identity)
        duplicate = previous is not None
        if previous:
            try:
                self.documents.load(previous.document)
            except (OSError, ValueError):
                previous = None
        if not previous:
            pages = parse_pdf(raw, 100)
            paper = PaperRecord(work_id=identity, version_id=identity, title=Path(name).stem or name,
                                authors=[], sources=['local'], venue='用户导入')
            metadata, _ = self.documents.save(paper, raw, pages, parser_version(), identity)
            with closing(self._connect()) as db, db:
                db.execute('''INSERT INTO imports VALUES (?, ?, ?, ?)
                              ON CONFLICT(id) DO UPDATE SET document=excluded.document''',
                           (identity, name, paper.model_dump_json(), json.dumps(metadata, ensure_ascii=False)))
            previous = self._import(identity)
        # Same bytes are the same paper: reuse the parsed text and keep the first title.
        return self._public(previous) | {'duplicate': duplicate}

    def _import(self, identity):
        if not isinstance(identity, str) or not LOCAL_ID.fullmatch(identity) or not self.db.is_file():
            return None
        with closing(self._connect()) as db:
            row = db.execute('SELECT paper, document FROM imports WHERE id=?', (identity,)).fetchone()
        return PinnedPaper(paper=PaperRecord.model_validate_json(row['paper']),
                           document=json.loads(row['document'])) if row else None

    @staticmethod
    def _public(item):
        return {'id': item.paper.version_id, 'title': item.paper.title,
                'page_count': item.document['page_count'], 'size_bytes': item.document['size_bytes']}

    def imports(self):
        if not self.db.is_file():
            return []
        with closing(self._connect()) as db:
            rows = db.execute('SELECT paper, document FROM imports ORDER BY rowid DESC').fetchall()
        return [self._public(PinnedPaper(paper=PaperRecord.model_validate_json(row['paper']),
                                        document=json.loads(row['document']))) for row in rows]

    def pdf(self, identity):
        record = self._import(identity)
        return self.documents.read_pdf(record.document) if record else None

    def conversation(self, identity):
        if not isinstance(identity, str) or not CONVERSATION_ID.fullmatch(identity) or not self.db.is_file():
            return []
        with closing(self._connect()) as db:
            rows = db.execute('SELECT * FROM turns WHERE conversation_id=? ORDER BY position', (identity,)).fetchall()
        return [{'job_id': row['job_id'], 'question': row['question'], 'imports': json.loads(row['imports']),
                 'local_only': bool(row['local_only']), 'status': row['status'], 'report_id': row['report_id'],
                 'error': row['error']} for row in rows]

    def recover_interrupted(self, sessions_root, reports_root):
        """Settle turns left 'running' by a workbench that stopped while a task was active."""
        if not self.db.is_file():
            return []
        with closing(self._connect()) as db:
            rows = db.execute("SELECT job_id FROM turns WHERE status='running'").fetchall()
        settled = []
        for row in rows:
            job = row['job_id']
            report = None
            checkpoint = sessions_root / f'{job}.sqlite'
            try:
                if checkpoint.is_file():
                    with closing(sqlite3.connect(checkpoint.as_uri() + '?mode=ro', uri=True)) as store:
                        found = store.execute('SELECT snapshot FROM checkpoint WHERE id = 1').fetchone()
                    snapshot = json.loads(found[0]) if found else {}
                    for candidate in ((snapshot.get('answer_repair') or {}).get('report_id'), snapshot.get('report_id')):
                        if (not snapshot.get('memory_pending') and isinstance(candidate, str) and REPORT_ID.fullmatch(candidate)
                                and (reports_root / candidate / 'report.md').is_file()):
                            report = candidate
                            break
            except (sqlite3.Error, ValueError, OSError):
                report = None
            if report:
                self.finish_turn(job, 'completed', report, None)
            else:
                self.finish_turn(job, 'interrupted', None, '工作台在调研进行时关闭。可从断点继续，或重新提问。')
            settled.append(job)
        return settled

    def turn(self, job):
        if not isinstance(job, str) or not JOB_ID.fullmatch(job) or not self.db.is_file():
            return None
        with closing(self._connect()) as db:
            row = db.execute('SELECT * FROM turns WHERE job_id=?', (job,)).fetchone()
        return dict(row) if row else None

    def context_papers(self, conversation_id, reports_root):
        """Papers carried over from the latest report, in the order follow-up ordinals use."""
        history = self.conversation(conversation_id)
        report = next((turn['report_id'] for turn in reversed(history) if turn['report_id']), None)
        try:
            papers = self._report_papers(report, reports_root)
        except (OSError, ValueError, KeyError):
            return []
        return [{'id': item.paper.version_id, 'title': item.paper.title,
                 'local': bool(LOCAL_ID.fullmatch(item.paper.version_id))} for item in papers]

    def report_conversations(self):
        if not self.db.is_file():
            return {}
        with closing(self._connect()) as db:
            return dict(db.execute('SELECT report_id, conversation_id FROM turns WHERE report_id IS NOT NULL'))

    def _report_papers(self, report_id, reports_root):
        if not report_id or not REPORT_ID.fullmatch(report_id):
            return []
        folder = reports_root / report_id
        path = folder / 'evidence.json'
        if folder.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > 10 * 1024 * 1024:
            return []
        data = json.loads(path.read_text(encoding='utf-8'))
        order = dict.fromkeys([*data.get('conversation_papers', []), *data.get('cited_ids', [])])
        return [PinnedPaper(paper=PaperRecord.model_validate(data['papers'][ref]), document=data['documents'].get(ref))
                for ref in order if ref in data.get('papers', {})]

    def _report_labels(self, report_id, reports_root):
        if not report_id or not REPORT_ID.fullmatch(report_id):
            return {}
        folder = reports_root / report_id
        path = folder / 'evidence.json'
        if folder.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > 10 * 1024 * 1024:
            return {}
        papers = json.loads(path.read_text(encoding='utf-8')).get('papers', {})
        return {ref: record['version_id'] for ref, record in papers.items()
                if re.fullmatch(r'P[0-9]{1,3}', ref) and isinstance(record, dict) and isinstance(record.get('version_id'), str)}

    def _report_findings(self, report_id, reports_root):
        if not report_id or not REPORT_ID.fullmatch(report_id):
            return []
        folder = reports_root / report_id
        path = folder / 'claims.json'
        if folder.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024:
            return []
        data = json.loads(path.read_text(encoding='utf-8'))
        return [item['statement'][:520] for item in data if item.get('published') and item.get('claim_type') != 'proposal'][:8]

    def prepare(self, question, imported, local_only, conversation_id, reports_root):
        history = self.conversation(conversation_id)
        if conversation_id is not None and not history:
            raise ValueError('没有找到要继续的会话。')
        if imported is None:
            imported = history[-1]['imports'] if history else []
        if local_only is None:
            local_only = history[-1]['local_only'] if history else False
        if local_only and not imported:
            raise ValueError('选择仅查导入论文时，请先选择至少一篇 PDF。')
        ordered = {}
        for identity in imported:
            item = self._import(identity)
            if item is None:
                raise ValueError('找不到所选论文，请刷新资料列表。')
            ordered[item.paper.version_id] = item
        report = next((turn['report_id'] for turn in reversed(history) if turn['report_id']), None)
        if not local_only:
            for item in self._report_papers(report, reports_root):
                if LOCAL_ID.fullmatch(item.paper.version_id) and item.paper.version_id not in imported:
                    continue
                ordered.setdefault(item.paper.version_id, item)
        papers = list(ordered.values())[:24]
        positions = paper_positions(question, len(papers))
        focus = [papers[position - 1].paper.version_id for position in positions if 1 <= position <= len(papers)]
        missing = [position for position in positions if not 1 <= position <= len(papers)]
        labels = self._report_labels(report, reports_root)
        pinned = {item.paper.version_id for item in papers}
        mentioned = paper_labels(question) if labels else []
        for label in mentioned:
            if labels.get(label) in pinned:
                focus.append(labels[label])
        focus = list(dict.fromkeys(focus))
        unresolved_labels = [label for label in mentioned if labels.get(label) not in pinned]
        # Keep only labels that refer to papers present in this turn; the mapping is context, not an instruction.
        previous_labels = {label: version for label, version in labels.items() if version in pinned}
        inputs = WorkspaceInput(conversation_id=conversation_id or 'chat-' + uuid4().hex, local_only=local_only,
                                papers=papers, previous_questions=[turn['question'] for turn in history[-3:]],
                                previous_findings=self._report_findings(report, reports_root),
                                focus_versions=focus, unresolved_positions=missing,
                                previous_labels=dict(list(previous_labels.items())[:60]),
                                unresolved_labels=unresolved_labels[:24])
        return inputs, imported

    def restart_turn(self, job):
        with closing(self._connect()) as db, db:
            db.execute("UPDATE turns SET status='running', error=NULL WHERE job_id=?", (job,))

    def start_turn(self, job, inputs, question, imported):
        with closing(self._connect()) as db, db:
            db.execute('''INSERT INTO turns (job_id, conversation_id, question, imports, local_only, status)
                          VALUES (?, ?, ?, ?, ?, 'running')''',
                       (job, inputs.conversation_id, question, json.dumps(imported), inputs.local_only))

    def finish_turn(self, job, status, report, error):
        with closing(self._connect()) as db, db:
            db.execute('UPDATE turns SET status=?, report_id=?, error=? WHERE job_id=?',
                       (status, report, error, job))
