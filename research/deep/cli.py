"""Deep research command-line modes and independent probes."""
import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from config import build_model, build_vision_model
from memory.cli import default_path
from research.arxiv_mcp import ARXIV_MCP_SOURCE
from research.checkpoint import CheckpointStore
from retrieval.config import options_for
from .agents import SKILLS
from .workspace import WorkspaceInput

OPENALEX_MCP = 'openalex-mcp'
DEFAULT_LIVE_TASK = '调研 LLM Agent 长期记忆的代表性方法，比较存储、检索、更新和局限，生成有原文证据的中文报告。'
PROGRESS_PREFIX = 'RESEARCH_PROGRESS '
RELIABLE_SUBAGENT_OPTIONS = {'max_subagent_tasks': 10, 'max_child_steps': 18, 'max_total_model_calls': 80}


def add_arguments(parser, commands):
    group = parser.add_argument_group('Advanced research')
    group.add_argument('--deep-research', action='store_true', help='Use document-grounded research with real providers')
    group.add_argument('--paper-sources', choices=(ARXIV_MCP_SOURCE, OPENALEX_MCP, 'arxiv', 'openalex'),
                       nargs='+', metavar='SOURCE', help='Default live source: arxiv-mcp')
    group.add_argument('--max-pdfs', type=int, help='Maximum uncached PDF acquisitions per task')
    group.add_argument('--max-search-requests', type=int)
    group.add_argument('--max-metadata-requests', type=int)
    group.add_argument('--max-parsed-pages', type=int)
    group.add_argument('--max-chunk-reads', type=int)
    group.add_argument('--enable-table-reading', action='store_true',
                       help='Enable on-demand, page-scoped Docling table reading')
    group.add_argument('--enable-figure-reading', action='store_true',
                       help='Locate PDF figures, render them and read them with the configured vision model')
    group.add_argument('--max-figure-reads', type=int, help='Maximum visual reads and re-checks per task (default: 6)')
    group.add_argument('--document-db', type=Path)
    group.add_argument('--document-root', type=Path)
    group.add_argument('--document-dataset', choices=('fixture', 'research'))
    group.add_argument('--enable-claim-review', action=argparse.BooleanOptionalAction, default=None,
                       help='Require semantic claim review (default in live deep research)')
    group.add_argument('--openalex-probe-mode', choices=('keyword', 'semantic', 'exact'),
                       help='Search mode for --probe-openalex')
    group.add_argument('--json-progress', action='store_true', help=argparse.SUPPRESS)
    group.add_argument('--workspace-input', type=Path, help=argparse.SUPPRESS)
    group.add_argument('--record-evaluation', action='store_true', help=argparse.SUPPRESS)
    commands.add_argument('--demo-deep-research', action='store_true', help='Run the offline PDF, evidence and delegation example')
    commands.add_argument('--probe-openalex', metavar='QUERY', help='Authorize and query the official OpenAlex MCP')
    commands.add_argument('--probe-openalex-tools', action='store_true', help='Authorize and inspect allowed MCP tool schemas')
    commands.add_argument('--probe-pdf', metavar='WORK_ID', help='Resolve a work and parse its available PDF')
    commands.add_argument('--probe-vision', type=Path, metavar='IMAGE', help='Send one local image to the configured vision API')
    commands.add_argument('--list-documents', action='store_true')


def requested(args):
    return (args.deep_research or args.demo_deep_research or args.probe_openalex is not None
            or args.probe_openalex_tools or args.probe_pdf is not None or args.probe_vision is not None or args.list_documents)


def extra_options(args):
    return args.record_evaluation or args.enable_table_reading or args.enable_figure_reading or any(value is not None for value in (args.paper_sources, args.max_pdfs, args.max_search_requests,
                                                args.max_metadata_requests, args.enable_claim_review,
                                                args.max_parsed_pages, args.max_chunk_reads, args.max_figure_reads, args.document_db,
                                                args.document_root, args.document_dataset, args.workspace_input))


def _documents(args, dataset):
    root = args.document_root or Path('workspace/documents')
    db = args.document_db or root / ('fixture-documents.sqlite' if dataset == 'fixture' else 'documents.sqlite')
    return db, root


def _print(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _progress(event):
    print(PROGRESS_PREFIX + json.dumps(event, ensure_ascii=False), flush=True)


def run_command(args, context_options, *, store=None, saved=None):
    from .documents import DocumentStore, open_pdf_downloader
    from .ledger import DeepLedger, ResourceBudget
    from .providers import arxiv_lookup_id, live_providers

    load_dotenv()
    if args.probe_vision:
        from .figures import probe_vision

        model = build_vision_model(build_model())
        _print({'model': model.model, 'response': probe_vision(model, args.probe_vision)})
        return
    if args.enable_table_reading and not (args.deep_research or args.demo_deep_research):
        raise ValueError('--enable-table-reading applies to a deep research task')
    if args.enable_figure_reading and not (args.deep_research or args.demo_deep_research):
        raise ValueError('--enable-figure-reading applies to a deep research task')
    if args.max_figure_reads is not None and not args.enable_figure_reading:
        raise ValueError('--max-figure-reads requires --enable-figure-reading')
    pdf_proxy = os.getenv('RESEARCH_PDF_PROXY', '').strip()
    if not saved and args.list_documents:
        dataset = args.document_dataset or 'research'
        db, root = _documents(args, dataset)
        _print(DocumentStore(db, root, dataset).list())
        return
    if not saved and (args.probe_openalex is not None or args.probe_openalex_tools):
        with live_providers([OPENALEX_MCP], 'mcp') as providers:
            provider = providers[OPENALEX_MCP]
            if args.probe_openalex_tools:
                _print(provider.discover())
            else:
                papers = provider.search(args.probe_openalex, 3, mode=args.openalex_probe_mode or 'keyword')
                _print({'source': OPENALEX_MCP, 'works': [paper.model_dump() for paper in papers],
                        'query_metadata': provider.last_search})
        return
    if not saved and args.probe_pdf is not None:
        from .openalex_mcp import lookup_id

        ident = args.probe_pdf.strip()
        if arxiv_id := arxiv_lookup_id(ident):
            ident = 'arxiv:' + arxiv_id
        db, root = _documents(args, 'research')
        sources = _sources(args.paper_sources, backend=args.search_backend)
        if set(sources) <= {'arxiv', ARXIV_MCP_SOURCE} and not arxiv_id:
            raise ValueError('--probe-pdf with arXiv expects an arXiv ID or an arxiv.org paper URL')
        if sources == [OPENALEX_MCP] and not lookup_id(ident):
            raise ValueError('--probe-pdf expects an OpenAlex work ID, DOI or arXiv ID')
        with live_providers(sources, args.search_backend or 'mcp') as providers, open_pdf_downloader(pdf_proxy) as downloader:
            budget = ResourceBudget({'pdf_downloads': 1})
            ledger = DeepLedger(providers, DocumentStore(db, root, 'research'), downloader, budget)
            papers = ledger.search(ident, 1, None, 'main')
            if not papers:
                raise ValueError('No work found for the supplied identifier')
            ref = papers[0]['paper_id']
            _print(ledger.fetch(ref, 'main') | {'outline': ledger.outline(ref)['sections']})
        return
    from .demo import TASK, DeepDemoModel, DemoDownloader, DemoProvider
    from .visual_demo import FIGURE_TASK, FigureDemoDownloader, FigureDemoModel, FigureDemoProvider, FigureDemoVision
    from .session import run_deep

    if saved:
        settings = saved['settings']
    else:
        demo = args.demo_deep_research
        if not demo and args.provider != 'openai':
            raise ValueError('--deep-research uses --provider openai; use --demo-deep-research for fixed offline data')
        if demo and args.provider not in (None, 'mock'):
            raise ValueError('--demo-deep-research uses a fixed model')
        dataset = 'fixture' if demo else 'research'
        if args.document_dataset and args.document_dataset != dataset:
            raise ValueError('Document dataset must match the selected research mode')
        if args.memory_dataset and args.memory_dataset != dataset:
            raise ValueError('Memory dataset must match the selected research mode')
        if args.memory_type or args.include_inactive or args.confirm_delete:
            raise ValueError('Memory maintenance options are separate commands')
        memory_flags = (args.memory_db or args.memory_read_only or args.memory_namespace != 'research'
                        or args.memory_dataset or args.memory_budget is not None or args.memory_top_k is not None)
        if memory_flags and not args.enable_memory:
            raise ValueError('Memory options require --enable-memory')
        db, root = _documents(args, dataset)
        workspace_input = WorkspaceInput.read(args.workspace_input) if args.workspace_input else None
        if workspace_input and demo:
            raise ValueError('--workspace-input is available for real research tasks')
        local_only = bool(workspace_input and workspace_input.local_only)
        sources = [] if local_only else _sources(args.paper_sources, demo=demo, backend=args.search_backend)
        reliable = not demo and (local_only or sources == [ARXIV_MCP_SOURCE])
        settings = dict(
            record_evaluation=args.record_evaluation,
            tables_enabled=args.enable_table_reading,
            figures_enabled=args.enable_figure_reading,
            reliability=reliable,
            demo=demo, task=args.task or ((FIGURE_TASK if args.enable_figure_reading else TASK) if demo else DEFAULT_LIVE_TASK),
            output_root=str(args.output or 'workspace/reports'),
            max_steps=args.max_steps if args.max_steps is not None else (30 if reliable else 24),
            min_cited_papers=args.min_cited_papers if args.min_cited_papers is not None else 1,
            enable_subagents=True, enable_claim_review=(not demo if args.enable_claim_review is None
                                                        else args.enable_claim_review),
            paper_sources=sources, write_run_memories=not demo,
            search_backend=args.search_backend or 'mcp', document_db=str(db), document_root=str(root),
            skills_root=str(args.skills_dir or SKILLS) if args.enable_skills or args.skill or args.skills_dir else None,
            initial_skills=args.skill, context_options=context_options,
            retrieval_options=options_for(args),
            resource_limits={key: val for key, val in {
                'pdf_downloads': 0 if local_only else args.max_pdfs if args.max_pdfs is not None else (8 if reliable else None),
                'metadata_requests': args.max_metadata_requests,
                'search_requests': (0 if local_only else (10 if reliable else 6) if args.max_search_requests is None and sources in ([ARXIV_MCP_SOURCE], [OPENALEX_MCP])
                                    else args.max_search_requests),
                'parsed_pages': args.max_parsed_pages if args.max_parsed_pages is not None else (400 if reliable else None),
                'chunk_reads': args.max_chunk_reads if args.max_chunk_reads is not None else (80 if reliable else None),
                'figure_reads': args.max_figure_reads,
            }.items() if val is not None},
            subagent_options=(RELIABLE_SUBAGENT_OPTIONS if reliable else {}) | {key: getattr(args, key) for key in (
                'max_subagent_tasks', 'max_child_steps', 'max_total_model_calls') if getattr(args, key) is not None})
        if workspace_input:
            settings['workspace_input'] = workspace_input.model_dump(mode='json')
        if args.enable_memory:
            settings['memory_options'] = dict(
                db=str(args.memory_db or default_path(dataset)), namespace=args.memory_namespace,
                read_only=args.memory_read_only, top_k=args.memory_top_k if args.memory_top_k is not None else 5,
                budget=args.memory_budget if args.memory_budget is not None else 1500)
    store = store or (CheckpointStore(args.session) if args.session else None)
    common = dict(settings=settings, store=store, saved=saved, trace=args.trace,
                  pause_after_batches=args.pause_after_batches, on_progress=_progress if args.json_progress else None)
    sources = settings['paper_sources']
    figures = settings.get('figures_enabled', False)
    if settings['demo']:
        model_type, provider_type, downloader_type = ((FigureDemoModel, FigureDemoProvider, FigureDemoDownloader)
                                                     if figures else (DeepDemoModel, DemoProvider, DemoDownloader))
        sources = {name: provider_type(name) for name in sources}
        run = run_deep(model_type(exaggerated=settings['enable_claim_review']), sources, downloader_type(),
                       child_model_for=lambda role, task: model_type(role),
                       vision_model=FigureDemoVision() if figures else None, **common)
    else:
        model = build_model()
        vision_model = build_vision_model(model) if figures else None
        with live_providers(sources, settings['search_backend']) as providers, open_pdf_downloader(pdf_proxy) as downloader:
            run = run_deep(model, providers, downloader, vision_model=vision_model, **common)
    print('Report:', run / 'report.md')
    print('Evidence:', run / 'evidence.json')
    print('Claims:', run / 'claim_reviews.json')


def _sources(chosen, *, demo=False, backend=None):
    default = ['arxiv', 'openalex'] if demo else ['arxiv' if backend == 'direct' else ARXIV_MCP_SOURCE]
    values = list(dict.fromkeys(chosen or default))
    if OPENALEX_MCP in values and (len(values) != 1 or demo):
        raise ValueError('OpenAlex MCP runs as a single source in live research. The offline replay uses fixtures.')
    return values
