"""Publish ResearchAgent's document and evidence operations over MCP stdio."""
import argparse
import asyncio
import json
import os
from contextlib import ExitStack
from pathlib import Path

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, TextContent, Tool

from research.arxiv_mcp import ARXIV_MCP_SOURCE
from research.checkpoint import CheckpointStore
from research.report import publish_run
from retrieval.config import build_retriever
from tools.registry import ToolExecutionError, dump

from .claims import ResearchAnswer, validate_evidence
from .documents import PDF_MAX, digest, open_pdf_downloader
from .ledger import DeepLedger, ResourceBudget, build_registry
from .providers import live_providers
from .publication import render_report
from .workspace import ResearchWorkspace

DOMAIN_TOOLS = {
    'search_paper_chunks', 'search_comparison_evidence', 'read_paper_chunk',
    'read_adjacent_chunks', 'register_evidence_span', 'read_evidence',
}


EXTERNAL_TOOLS = {'search_papers', 'read_paper', 'fetch_paper_pdf'}


class ResearchTools:
    def __init__(self, work, paths, mode, focus=(), *, providers=None, downloader=None):
        self.work = work
        self.paths = paths
        self.mode = mode
        self.focus = frozenset(focus)
        self.providers = providers or {}
        self.downloader = downloader
        self.store = CheckpointStore(work / 'evidence.sqlite')
        self.ledger = None

    def open(self):
        workspace = ResearchWorkspace(self.work)
        identity = {'paths': [str(path) for path in self.paths], 'mode': self.mode,
                    'sources': sorted(self.providers)}
        saved = self.store.load() if self.store.path.exists() else None
        if saved and saved['input'] != identity:
            raise ValueError('This session has a different PDF selection or retrieval mode.')
        budget = ResourceBudget(used=saved['ledger']['used'] if saved else None)
        ledger = DeepLedger(self.providers, workspace.documents, self.downloader, budget, saved['ledger'] if saved else None,
                            retriever=build_retriever(mode=self.mode, rerank=self.mode == 'hybrid'),
                            structured_retrieval=True)
        if not saved:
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
        if self.focus - ledger.papers.keys():
            raise ValueError('The referenced paper is outside the selected PDFs.')
        self.identity, self.ledger = identity, ledger
        self.registry = self.tools(ledger)

    def tools(self, ledger):
        paper_scope = self.focus or (None if self.providers else set(ledger.papers))
        allowed = DOMAIN_TOOLS | (EXTERNAL_TOOLS if self.providers else set())
        if self.focus:
            allowed -= {'search_papers'}
        registry = build_registry(ledger, actor='main', allowed=allowed, paper_scope=paper_scope)

        @registry.tool
        def list_papers() -> list[dict]:
            """List selected and discovered papers in their fixed order. Use the listed IDs for reading."""
            return [{'paper_id': paper_id, 'title': paper.title, 'version_id': paper.version_id,
                     'pages': ledger.refs.get(paper_id, {}).get('page_count'),
                     'in_scope': paper_scope is None or paper_id in paper_scope}
                    for paper_id, paper in ledger.papers.items()]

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

    def execute(self, name, arguments):
        if self.ledger is None:
            self.open()
        try:
            result = self.registry.execute(name, dump(arguments))
            if result['ok'] and name == 'register_evidence_span':
                record = self.ledger.require_evidence(result['result']['evidence_id'])
                result = {'ok': True, 'result': record}
            if result['ok'] and name in {'read_paper', 'read_paper_chunk', 'read_adjacent_chunks', 'read_evidence',
                                         'register_evidence_span'}:
                # These verified results are the payload returned to the Harness.
                self.ledger.observe_context('main', [{'role': 'tool', 'content': dump(result)}])
            self.store.save({'input': self.identity, 'ledger': self.ledger.manifest()})
        except Exception:
            # Drop in-memory mutations if a checkpoint write fails.
            self.ledger = None
            raise
        return CallToolResult(isError=not result['ok'], content=[TextContent(type='text', text=dump(result))])


async def serve(tools):
    server = Server('researchagent')
    lock = asyncio.Lock()
    template = DeepLedger(tools.providers, None, None, ResourceBudget(), structured_retrieval=True)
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
    args = parser.parse_args()
    work = args.workspace.resolve()
    settings = json.loads((work / 'research-input.json').read_text(encoding='utf-8'))
    sources = [ARXIV_MCP_SOURCE] if settings.get('arxiv') else []
    with ExitStack() as stack:
        providers = stack.enter_context(live_providers(sources, 'mcp'))
        downloader = stack.enter_context(open_pdf_downloader(os.getenv('RESEARCH_PDF_PROXY'))) if providers else None
        tools = ResearchTools(work, [Path(path) for path in settings['pdfs']], settings['mode'], args.focus,
                              providers=providers, downloader=downloader)
        asyncio.run(serve(tools))


if __name__ == '__main__':
    main()
