"""Publish ResearchAgent's document and evidence operations over MCP stdio."""
import argparse
import asyncio
import json
import os
from contextlib import ExitStack
from pathlib import Path
from typing import Annotated

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, TextContent, Tool
from pydantic import Field

from context.token_counter import Utf8TokenCounter
from memory.manager import MemoryManager
from subagents.budget import RunBudget
from research.arxiv_mcp import ARXIV_MCP_SOURCE
from research.checkpoint import CheckpointStore
from research.report import publish_run
from retrieval.config import build_retriever
from tools.registry import ToolExecutionError, dump

from .claims import ResearchAnswer, Reviews, check_reviews, validate_evidence
from .documents import PDF_MAX, digest, open_pdf_downloader
from .figures import VisionReader
from .ledger import DeepLedger, PaperID, ResourceBudget, build_registry
from .providers import live_providers
from .publication import render_report
from .workspace import ResearchWorkspace, WorkspaceInput

DOMAIN_TOOLS = {
    'search_paper_chunks', 'search_comparison_evidence', 'read_paper_chunk',
    'read_adjacent_chunks', 'register_evidence_span', 'read_evidence',
}


EXTERNAL_TOOLS = {'search_papers', 'read_paper', 'fetch_paper_pdf'}
TABLE_TOOLS = {'search_paper_visuals', 'read_paper_table', 'register_table_evidence'}
FIGURE_TOOLS = {'search_paper_visuals', 'read_paper_figure', 'register_figure_evidence'}
ROLE_ACTOR = {'direct': 'main', 'reader': 'main', 'searcher': 'searcher', 'reviewer': 'reviewer'}


class ResearchTools:
    def __init__(self, work, paths, mode, focus=(), *, providers=None, downloader=None, workflow=None, role='direct', vision_model=None):
        self.work = work
        self.paths = paths
        self.mode = mode
        self.focus = frozenset(focus)
        self.providers = providers or {}
        self.downloader = downloader
        self.workflow = workflow
        self.role = role
        self.actor = ROLE_ACTOR[role]
        self.handoff = {}
        options = workflow or {}
        self.vision_model = vision_model
        self.memory = MemoryManager(db=Path(options['workspace_root']) / 'memory' / 'research.sqlite',
                                    namespace='research', dataset='research') if (
            options.get('memory') and role in ('searcher', 'reader')) else None
        self.store = CheckpointStore(work / 'evidence.sqlite')
        self.ledger = None

    def open(self):
        workspace = ResearchWorkspace(self.workflow['workspace_root'] if self.workflow else self.work)
        identity = self.workflow or {'paths': [str(path) for path in self.paths], 'mode': self.mode,
                                     'sources': sorted(self.providers)}
        saved = self.store.load() if self.store.path.exists() else None
        if saved and saved['input'] != identity:
            raise ValueError('This session has a different PDF selection or retrieval mode.')
        self.handoff = saved.get('handoff', {}) if saved else {}
        if self.memory:
            self.memory.bind(self.handoff.setdefault('memory', {}), self.workflow['task'], Utf8TokenCounter())
        budget = ResourceBudget(limits=(self.workflow or {}).get('limits'), used=saved['ledger']['used'] if saved else None)
        ledger = DeepLedger(self.providers, workspace.documents, self.downloader, budget, saved['ledger'] if saved else None,
                            retriever=build_retriever(mode=self.mode, rerank=self.mode == 'hybrid'),
                            structured_retrieval=True, tables_enabled=(self.workflow or {}).get('tables', False),
                            figures_enabled=(self.workflow or {}).get('figures', False))
        if self.vision_model:
            self.vision_budget = RunBudget(saved={'calls': self.handoff.get('vision_calls', [])})
            ledger.vision = VisionReader(self.vision_model, self.vision_budget, 1)
        if not saved and self.workflow:
            inputs = WorkspaceInput.read(Path(self.workflow['workspace_input']))
            for item in inputs.papers:
                ledger.pin_paper(item.paper, item.document)
            self.store.create({'input': identity, 'ledger': ledger.manifest(), 'handoff': {}})
        elif not saved:
            imported = []
            for path in self.paths:
                with path.open('rb') as source:
                    raw = source.read(PDF_MAX + 1)
                imported.append(workspace.import_pdf(path.name, raw)['id'])
            if len(imported) != len(set(imported)):
                raise ValueError('The selection contains duplicate PDF contents.')
            if imported:
                inputs, _ = workspace.prepare('', imported, True, None, self.work / 'reports')
                for item in inputs.papers:
                    ledger.pin_paper(item.paper, item.document)
            self.store.create({'input': identity, 'ledger': ledger.manifest()})
        if self.workflow:
            self.focus = frozenset(self.workflow['focus'])
        if self.focus - ledger.papers.keys():
            raise ValueError('The referenced paper is outside the selected PDFs.')
        self.identity, self.ledger = identity, ledger
        self.registry = self.tools(ledger)

    def targets(self):
        return {claim['claim_id']: claim for claim in self.handoff.get('draft', [None, []])[1]
                if claim['claim_type'] != 'proposal'}

    def tools(self, ledger):
        paper_scope = self.focus or (None if self.providers else set(ledger.papers))
        allowed = DOMAIN_TOOLS | (EXTERNAL_TOOLS if self.providers else set())
        if self.focus:
            allowed -= {'search_papers'}
        evidence_scope = None
        if self.role == 'searcher':
            allowed = {'search_papers', 'read_paper'}
        elif self.role == 'reader':
            selected = {*self.workflow['pinned'], *self.handoff.get('papers', [])}
            paper_scope = self.focus or selected
            allowed |= TABLE_TOOLS if ledger.tables_enabled else set()
            allowed |= FIGURE_TOOLS if ledger.figures_enabled else set()
            allowed -= {'search_papers'}
        elif self.role == 'reviewer':
            evidence_scope = {eid for claim in self.targets().values() for eid in claim['evidence_ids']}
            allowed = {'read_evidence'}
            if ledger.figures_enabled:
                allowed.add('inspect_figure_evidence')
        registry = build_registry(ledger, actor=self.actor, allowed=allowed, paper_scope=paper_scope,
                                  discovered_only=self.role == 'searcher', evidence_scope=evidence_scope)

        def list_papers() -> list[dict]:
            """List selected and discovered papers in their fixed order. Use the listed IDs for reading."""
            return [{'paper_id': paper_id, 'title': paper.title, 'version_id': paper.version_id,
                     'pages': ledger.refs.get(paper_id, {}).get('page_count'),
                     'in_scope': paper_scope is None or paper_id in paper_scope}
                    for paper_id, paper in ledger.papers.items()]

        if self.role != 'reviewer':
            registry.tool(list_papers)
        if self.memory:
            self.memory.register(registry)
        if self.role != 'direct':
            self.register_handoff(registry, ledger, paper_scope)
            return registry

        @registry.tool
        def publish_report(answer: ResearchAnswer) -> dict:
            """Save a report after checking source references. Read each cited evidence ID first."""
            prepared = validate_evidence(answer, ledger)
            if len(prepared[1]) != len(answer.claims):
                raise ToolExecutionError('INVALID_CITATIONS', 'Every factual claim needs evidence IDs read in this session.')
            factual_papers = {ledger.evidence[eid]['paper_id'] for claim in prepared[1]
                              if claim['claim_type'] != 'proposal' for eid in claim['evidence_ids']}
            cited_papers = {ledger.evidence[eid]['paper_id'] for claim in prepared[1] for eid in claim['evidence_ids']}
            if paper_scope is not None and cited_papers - paper_scope:
                raise ToolExecutionError('PAPER_SCOPE_DENIED', 'Use evidence from the papers in scope for this question.')
            required = self.focus or {ref for ref, paper in ledger.papers.items() if 'local' in paper.sources}
            missing = sorted(required - factual_papers)
            report, status, citations, papers, claims = render_report(
                ledger, prepared, [], max(1, len(required)), 'research', detailed=True, required_papers=required)
            evidence = {eid: ledger.evidence[eid] for eid in citations}
            receipt = {'status': status, 'paper_ids': papers, 'missing_paper_ids': missing, 'records': evidence,
                       'queries': ledger.queries}
            payload = dump(receipt)
            run = self.work / 'reports' / digest(report + payload)[:32]
            publish_run(run, {'report.md': report, 'evidence.json': payload, 'claims.json': dump(claims), 'claim_reviews.json': '[]'})
            return {'status': status, 'report_id': run.name, 'evidence_ids': citations,
                    'paper_ids': papers, 'missing_paper_ids': missing}

        return registry

    def register_handoff(self, registry, ledger, paper_scope):
        if self.role == 'searcher':
            @registry.tool
            def submit_papers(paper_ids: Annotated[list[PaperID], Field(max_length=5)]) -> dict:
                """Hand off up to five candidate paper IDs returned by this Searcher. An empty list records no usable hits."""
                if len(set(paper_ids)) != len(paper_ids) or not set(paper_ids) <= ledger.discovered(self.actor):
                    raise ToolExecutionError('PAPER_SCOPE_DENIED', 'Submit distinct paper IDs from your search results.')
                self.handoff['papers'] = paper_ids
                return {'paper_ids': paper_ids}
        elif self.role == 'reader':
            @registry.tool
            def submit_draft(answer: ResearchAnswer) -> dict:
                """Send structured claims with verified evidence IDs to the independent Reviewer. Do not put citation IDs in claim text."""
                prepared = validate_evidence(answer, ledger)
                if len(prepared[1]) != len(answer.claims):
                    raise ToolExecutionError('INVALID_CITATIONS', 'Every factual claim needs registered and read evidence.')
                if any(ledger.evidence[eid]['paper_id'] not in paper_scope
                       for claim in prepared[1] for eid in claim['evidence_ids']):
                    raise ToolExecutionError('PAPER_SCOPE_DENIED', 'Cite only papers assigned to this Reader.')
                self.handoff.pop('reviews', None)
                self.handoff['draft'] = prepared
                return {'claim_ids': [item['claim_id'] for item in prepared[1]]}
        else:
            @registry.tool
            def get_claims() -> list[dict]:
                """Load only the factual and inferential claims assigned to this Reviewer."""
                return list(self.targets().values())

            @registry.tool
            def submit_reviews(answer: Reviews) -> dict:
                """Return exactly one verdict for every assigned claim after reading its cited evidence."""
                try:
                    rows = check_reviews(answer.reviews, self.targets(),
                                         seen=lambda eid: ledger.received_evidence(self.actor, eid))
                except ValueError as exc:
                    raise ToolExecutionError('INVALID_REVIEW', str(exc)) from exc
                self.handoff['reviews'] = rows
                return {'reviewed_claims': [row['claim_id'] for row in rows]}

    def execute(self, name, arguments):
        if self.ledger is None:
            self.open()
        try:
            result = self.registry.execute(name, dump(arguments))
            if result['ok'] and name == 'register_evidence_span':
                record = self.ledger.require_evidence(result['result']['evidence_id'])
                result = {'ok': True, 'result': record}
            if result['ok'] and name in {'read_paper', 'read_paper_chunk', 'read_adjacent_chunks', 'read_evidence',
                                         'register_evidence_span', 'read_paper_table', 'read_paper_figure'}:
                # These verified results are the payload returned to the Harness.
                self.ledger.observe_context(self.actor, [{'role': 'tool', 'content': dump(result)}])
            if result['ok'] and name == 'search_papers' and self.role == 'searcher':
                self.ledger.observe_context(self.actor, [{'role': 'tool', 'content': dump(result)}])
            if self.vision_model:
                self.handoff['vision_calls'] = self.vision_budget.calls
            self.store.save({'input': self.identity, 'ledger': self.ledger.manifest(), 'handoff': self.handoff})
        except Exception:
            # Drop in-memory mutations if a checkpoint write fails.
            self.ledger = None
            raise
        return CallToolResult(isError=not result['ok'], content=[TextContent(type='text', text=dump(result))])


async def serve(tools):
    server = Server('researchagent')
    lock = asyncio.Lock()
    template = DeepLedger(tools.providers, None, None, ResourceBudget(), structured_retrieval=True,
                          tables_enabled=(tools.workflow or {}).get('tables', False),
                          figures_enabled=(tools.workflow or {}).get('figures', False))
    schemas = [row['function'] for row in tools.tools(template).schemas()]
    for spec in schemas:
        if spec['name'] == 'register_evidence_span':
            spec['description'] += ' Returns the verified excerpt with its evidence ID and PDF page for citation.'

    @server.list_tools()
    async def list_tools():
        return [Tool(name=spec['name'], description=spec['description'], inputSchema=spec['parameters'])
                for spec in schemas]

    @server.call_tool()
    async def call_tool(name, arguments):
        async with lock:
            return await asyncio.to_thread(tools.execute, name, arguments)

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument('--focus', action='append', default=[])
    parser.add_argument('--role', choices=tuple(ROLE_ACTOR), default='direct')
    args = parser.parse_args()
    work = args.workspace.resolve()
    is_workflow = args.role != 'direct'
    settings = json.loads((work / ('workflow.json' if is_workflow else 'research-input.json')).read_text(encoding='utf-8'))
    sources = [ARXIV_MCP_SOURCE] if settings.get('arxiv') and args.role != 'reviewer' else []
    with ExitStack() as stack:
        providers = stack.enter_context(live_providers(sources, 'mcp'))
        downloader = stack.enter_context(open_pdf_downloader(os.getenv('RESEARCH_PDF_PROXY'))) if providers else None
        vision = None
        if settings.get('figures') and args.role in ('reader', 'reviewer'):
            from config import build_vision_model

            vision = build_vision_model()
        tools = ResearchTools(work, [Path(path) for path in settings.get('pdfs', [])], settings['mode'], args.focus,
                              providers=providers, downloader=downloader, workflow=settings if is_workflow else None,
                              role=args.role, vision_model=vision)
        asyncio.run(serve(tools))


if __name__ == '__main__':
    main()
