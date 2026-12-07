import argparse
import json
import sqlite3
import unittest
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from config import build_model
from memory.cli import add_memory_arguments, default_path, memory_command, run_memory_command
from mcp_integration.config import load_mcp_config
from mcp_integration.manager import MCPManager
from mcp_integration.workflow import DemoMcpModel, build_mcp_registry, run_mcp_task
from research.arxiv_client import ArxivClient
from research.arxiv_mcp import open_arxiv_mcp
from research.deep import cli as deep_cli
from research.checkpoint import CheckpointStore, ResearchPaused
from research.context_demo import ContextDemoClient, ContextDemoModel
from research.fixture import FixtureClient, ResearchMock
from research.memory_workflow_demo import MemoryDemoClient, MemoryDemoModel
from research.service import run_research
from research.evidence import EvidenceLedger, build_research_registry
from research.skill_demo import SkillDemoClient, SkillDemoModel
from research.subagent_demo import DemoParentModel, DemoWorkerModel, SubAgentDemoClient
from research.subagent_profiles import research_agents
from retrieval.config import add_arguments as add_retrieval_arguments, options_for as retrieval_options_for
from skill_system.loader import SkillLoader
from skill_system.manager import DEFAULT_ROOT
from skill_system.registry import SkillRegistry

DEFAULT_TASK = '调研 LLM Agent Memory 的主要技术路线和局限，生成带引用的中文报告。'


def main():
    p = argparse.ArgumentParser(description='ResearchAgent V1.0 — Evidence-grounded research')
    p.add_argument('task', nargs='?')
    p.add_argument('--provider', choices=['mock', 'context-demo', 'openai'])
    p.add_argument('--search-backend', choices=['direct', 'mcp'], help='Select the arXiv search transport (default: direct)')
    p.add_argument('--legacy-research', action='store_true', help='Use the older arXiv abstract-only research baseline')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--context-window', type=int, metavar='TOKENS', help='Enable the estimated context budget using this model window')
    p.add_argument('--reserve-output-tokens', dest='reserve_output', type=int, metavar='TOKENS',
                   help='Subtract this amount from the configured window (default: 4096 when enabled)')
    p.add_argument('--tokenizer', metavar='ENCODING', help='Use a named tiktoken encoding (default: UTF-8 byte heuristic)')
    p.add_argument('--offload-chars', type=int, metavar='CHARS', help='Offload successful tool results above this size (default: 12000)')
    p.add_argument('--keep-recent-batches', type=int, metavar='N', help='Minimum complete tool batches to keep in context (default: 2)')
    p.add_argument('--min-cited-papers', type=int, help='Require this many distinct cited papers in the saved report')
    p.add_argument('--output')
    session = p.add_mutually_exclusive_group()
    session.add_argument('--session', metavar='DB', help='Start a new task with a SQLite checkpoint file')
    session.add_argument('--resume', metavar='DB', help='Resume a saved task from its SQLite checkpoint')
    p.add_argument('--pause-after-batches', type=int, metavar='N', help='Pause after N completed tool batches in total')
    p.add_argument('--trace', action='store_true', help='Print raw tool arguments and results (avoid sensitive data)')
    p.add_argument('--show-tools', action='store_true')
    p.add_argument('--offline-test', action='store_true')
    p.add_argument('--mcp-config', metavar='FILE', help='Server configuration for the generic MCP commands')
    p.add_argument('--enable-skills', action='store_true', help='Enable model-selected skills for a research task')
    p.add_argument('--skill', action='append', default=[], metavar='NAME', help='Activate a skill before starting (repeatable)')
    p.add_argument('--skills-dir', type=Path, metavar='PATH', help='Path to a trusted local skill collection')
    p.add_argument('--enable-subagents', action='store_true', help='Allow the research agent to delegate to specialist agents')
    p.add_argument('--max-subagent-tasks', type=int, metavar='N')
    p.add_argument('--max-child-steps', type=int, metavar='N')
    p.add_argument('--max-total-model-calls', type=int, metavar='N')
    probe = p.add_mutually_exclusive_group()
    probe.add_argument('--list-agents', action='store_true', help='List research subagent roles')
    probe.add_argument('--show-agent', metavar='NAME', help='Print one subagent role and its permissions')
    probe.add_argument('--demo-subagents', action='store_true', help='Run offline delegation with a replay model')
    probe.add_argument('--list-skills', action='store_true', help='List skill names and descriptions')
    probe.add_argument('--show-skill', metavar='NAME', help='Print one skill and its instructions')
    probe.add_argument('--demo-skills', action='store_true', help='Run the offline skill activation and resource demo')
    probe.add_argument('--probe-model', action='store_true', help='Send one short Chat Completions request without starting arXiv')
    probe.add_argument('--probe-arxiv', metavar='QUERY', help='Live direct arXiv search, no LLM')
    probe.add_argument('--probe-mcp', metavar='QUERY', help='Discover and call the arXiv MCP search tool, no LLM')
    probe.add_argument('--list-mcp-tools', action='store_true', help='List registered local and MCP function schemas')
    probe.add_argument('--demo-mcp', action='store_true', help='Run the offline MCP example with the mock model')
    probe.add_argument('--mcp-task', metavar='TASK', help='Run a real model task with configured tools')
    add_memory_arguments(p, probe)
    deep_cli.add_arguments(p, probe)
    add_retrieval_arguments(p)
    args = p.parse_args()
    explicit_command = any(getattr(args, action.dest) for action in probe._group_actions)
    if (args.provider == 'openai' and not args.search_backend and not args.legacy_research
            and not args.resume and not args.show_tools and not explicit_command):
        args.deep_research = True
    retrieval_options = retrieval_options_for(args)
    if args.resume and retrieval_options:
        p.error('--resume uses the retrieval settings in the checkpoint')
    context_options = {key: getattr(args, key) for key in ('context_window', 'reserve_output', 'tokenizer',
                                                         'offload_chars', 'keep_recent_batches')
                       if getattr(args, key) is not None}
    generic_mcp = args.list_mcp_tools or args.demo_mcp or args.mcp_task is not None
    skill_options = args.enable_skills or args.skill or args.skills_dir is not None
    subagent_limits = {key: getattr(args, key) for key in ('max_subagent_tasks', 'max_child_steps', 'max_total_model_calls')
                       if getattr(args, key) is not None}
    subagents_enabled = args.enable_subagents or args.demo_subagents
    if args.min_cited_papers is not None and args.min_cited_papers < 1:
        p.error('--min-cited-papers must be a positive integer')
    if args.offline_test:
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover('tests'))
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if deep_cli.requested(args):
        if args.resume or (args.deep_research and (args.legacy_research or args.probe_openalex_tools
                                                   or args.probe_vision is not None
                                                   or args.probe_pdf is not None or args.probe_openalex is not None
                                                   or args.list_documents or args.demo_deep_research)):
            p.error('Use one deep research mode or probe, or resume an existing checkpoint')
        if (args.probe_pdf is not None or args.probe_vision is not None or args.probe_openalex is not None or args.probe_openalex_tools
                or args.list_documents) and (
            args.task or args.session or args.enable_memory or args.enable_subagents
        ):
            p.error('Probes and document listing are independent of a research task')
        if args.deep_research and (memory_command(args) or generic_mcp or args.demo_subagents or args.demo_skills
                                   or args.probe_model or args.probe_arxiv is not None or args.probe_mcp is not None
                                   or args.list_agents or args.show_agent or args.list_skills or args.show_skill
                                   or args.demo_memory_task or args.show_tools or args.mcp_config):
            p.error('Use --deep-research with the research task entry point')
        try:
            deep_cli.run_command(args, context_options)
        except ResearchPaused as exc:
            print(f'Paused: {exc}. Checkpoint: {args.session}')
        except (RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
            p.exit(1, f'Deep research failed: {exc}\n')
        return
    if deep_cli.extra_options(args):
        p.error('Document and deep research options require a deep research mode')
    memory_enabled = args.enable_memory or args.demo_memory_task is not None
    memory_runtime_flags = (args.enable_memory or args.memory_read_only or args.memory_top_k is not None
                            or args.memory_budget is not None)
    if memory_command(args):
        if args.task is not None or args.session or args.resume or args.provider or memory_runtime_flags:
            p.error('Memory store commands run independently of research sessions')
        try:
            run_memory_command(args)
        except (ValueError, OSError, sqlite3.Error) as exc:
            p.exit(1, f'Memory command failed: {exc}\n')
        return
    if args.memory_type or args.include_inactive or args.confirm_delete:
        p.error('Memory listing and maintenance flags require a memory store command')
    if args.resume and (memory_enabled or memory_runtime_flags or args.memory_db or args.memory_dataset
                        or args.memory_namespace != 'research'):
        p.error('--resume uses the memory settings in the checkpoint')
    if not memory_enabled and (memory_runtime_flags or args.memory_db or args.memory_dataset
                               or args.memory_namespace != 'research'):
        p.error('Memory options require --enable-memory or --demo-memory-task')
    if args.demo_memory_task and (args.provider or args.task or args.search_backend or skill_options or subagents_enabled):
        p.error('--demo-memory-task uses a fixed model, evidence source and task')
    if memory_enabled and (generic_mcp or args.probe_model or args.probe_arxiv is not None or args.probe_mcp is not None
                           or args.list_agents or args.show_agent or args.list_skills or args.show_skill or args.show_tools):
        p.error('Task memory applies to the research report entry point')
    if args.show_tools:
        print(json.dumps(build_research_registry(EvidenceLedger(FixtureClient())).schemas(), ensure_ascii=False, indent=2))
        return
    if args.resume and any(value is not None for value in
                           (args.task, args.provider, args.search_backend, args.max_steps, args.min_cited_papers, args.output)):
        p.error('--resume uses the saved task, providers, budgets and output directory')
    if (args.provider or 'mock') in ('mock', 'context-demo') and args.task:
        p.error('Offline demos use fixed synthetic evidence; use --provider openai for your own research task')
    if args.search_backend and args.provider != 'openai':
        p.error('--search-backend requires --provider openai. Use --probe-mcp to check the server without an LLM.')
    if args.mcp_config and not generic_mcp:
        p.error('--mcp-config applies to --list-mcp-tools, --demo-mcp, or --mcp-task')
    if generic_mcp and any(value is not None for value in
                           (args.task, args.session, args.resume, args.search_backend, args.output,
                            args.min_cited_papers, args.pause_after_batches)):
        p.error('Generic MCP commands cannot be combined with research report and session options')
    if args.mcp_task is not None and args.provider != 'openai':
        p.error('--mcp-task requires --provider openai')
    if skill_options and (generic_mcp or args.probe_model or args.probe_mcp is not None or args.probe_arxiv is not None):
        p.error('Skill options apply to research tasks and skill commands')
    if args.resume and (skill_options or args.demo_skills or args.list_skills or args.show_skill):
        p.error('--resume uses the skill settings in the checkpoint')
    if args.demo_skills and (args.provider or args.skill or args.skills_dir is not None):
        p.error('--demo-skills uses the bundled skills and a fixed offline model')
    if args.resume and (subagents_enabled or subagent_limits or args.list_agents or args.show_agent):
        p.error('--resume uses the subagent settings in the checkpoint')
    if subagent_limits and not subagents_enabled:
        p.error('Subagent budget options require --enable-subagents or --demo-subagents')
    if subagents_enabled and (generic_mcp or args.probe_model or args.probe_mcp is not None or args.probe_arxiv is not None):
        p.error('Subagent delegation is available on the research entry point')
    if args.demo_subagents and args.provider:
        p.error('--demo-subagents uses a fixed offline model')
    if args.enable_subagents and args.provider != 'openai' and not args.demo_subagents:
        p.error('Use --provider openai with --enable-subagents, or run --demo-subagents')
    checkpoint_path = args.resume or args.session
    try:
        if args.list_agents or args.show_agent:
            agents = research_agents()
            if args.list_agents:
                print(json.dumps(agents.catalog(), ensure_ascii=False, indent=2))
            else:
                spec = agents.get(args.show_agent)
                if spec is None:
                    raise ValueError(f'Unknown subagent role: {args.show_agent}')
                print(json.dumps(asdict(spec), ensure_ascii=False, indent=2))
            return
        if args.list_skills or args.show_skill:
            loader = SkillLoader()
            registry = SkillRegistry.discover(args.skills_dir or DEFAULT_ROOT, loader)
            if args.list_skills:
                items = registry.list_skills()
                print(f'Available Skills: {len(items)}')
                for item in items:
                    print(f'{item.name}\n  {item.description}')
            else:
                metadata = registry.get(args.show_skill)
                if metadata is None:
                    raise ValueError(f'Unknown skill: {args.show_skill}')
                skill = loader.load_skill(metadata)
                print(f'{metadata.name} — {metadata.description}\n\n{skill.instructions}')
            return
        if generic_mcp:
            path = args.mcp_config or Path(__file__).with_name('mcp_servers.json')
            with MCPManager(load_mcp_config(path)) as manager:
                registry = build_mcp_registry(manager)
                if args.list_mcp_tools:
                    print(json.dumps(registry.schemas(), ensure_ascii=False, indent=2))
                    return
                model = DemoMcpModel() if args.demo_mcp else build_model()
                task = 'Search the two demo catalogs and count the titles.' if args.demo_mcp else args.mcp_task
                max_steps = args.max_steps if args.max_steps is not None else 16
                print(run_mcp_task(model, registry, task, max_steps=max_steps, trace=args.trace,
                                   context_options=context_options))
            return
        if args.probe_model:
            model = build_model()
            start = monotonic()
            if model.report_format != 'prompt':
                from research.deep.claims import ResearchAnswer, parse_answer, structured_content

                example = ('{"probe":"ok"}' if model.report_format == 'json_schema' else
                           '{"title":"Model probe","claims":[],"limitations":[]}')
                messages = [{'role': 'user', 'content': 'Return exactly this JSON object: ' + example}]
                response = model.invoke(messages, [], response_format=model.response_format_for(ResearchAnswer))
                parse_answer(structured_content(response))
                print(f'Model probe passed ({model.report_format}, {monotonic() - start:.2f}s).')
                return
            response = model.invoke([{'role': 'user', 'content': 'Reply with OK only.'}], [])
            choices = response.get('choices') or []
            message = choices[0].get('message', {}) if choices else {}
            if not isinstance(message.get('content'), str) or not message['content'].strip():
                raise RuntimeError('Model API returned no text in the probe response')
            print(f'Model probe passed ({monotonic() - start:.2f}s).')
            return
        if args.probe_arxiv is not None:
            print(json.dumps(ArxivClient().search(args.probe_arxiv, 3), ensure_ascii=False, indent=2))
            return
        if args.probe_mcp is not None:
            with open_arxiv_mcp() as client:
                data = {'tool': client.search_tool.name, 'input_schema': client.search_tool.inputSchema,
                        'papers': client.search(args.probe_mcp, 3)}
            print(json.dumps(data, ensure_ascii=False, indent=2))
            return
        store = CheckpointStore(checkpoint_path) if checkpoint_path else None
        saved = store.load() if args.resume else None
        if saved and saved.get('mode') == 'deep':
            if context_options:
                p.error('--resume uses the deep research context settings in the checkpoint')
            deep_cli.run_command(args, context_options, store=store, saved=saved)
            return
        if saved:
            settings = {**saved['settings']}
            source = saved['evidence']['source']
            print(f"Resuming after {saved['runtime']['completed_batches']} completed tool batches", flush=True)
        else:
            settings = {
                'task': args.task if args.task is not None else DEFAULT_TASK,
                'output_root': args.output or 'workspace',
                'max_steps': args.max_steps if args.max_steps is not None else 16,
                'min_cited_papers': args.min_cited_papers if args.min_cited_papers is not None else 1,
            }
            source = 'fixture'
            if args.demo_memory_task:
                source = f'fixture-memory-{args.demo_memory_task}'
                label = '首次' if args.demo_memory_task == 'a' else '复核'
                settings['task'] = f'{label}调研 Synthetic Agent Memory 的检索方法。'
            elif args.demo_subagents:
                source = 'fixture-subagents'
                settings['min_cited_papers'] = args.min_cited_papers or 3
            elif args.demo_skills:
                source = 'fixture-skills'
                settings['min_cited_papers'] = args.min_cited_papers or 3
                settings['skills_dir'] = DEFAULT_ROOT
            elif args.provider == 'context-demo':
                source = 'fixture-context'
            elif args.provider == 'openai':
                source = 'arxiv-mcp' if args.search_backend == 'mcp' else 'arxiv'
            if args.enable_skills or args.skill or args.skills_dir is not None:
                settings['skills_dir'] = args.skills_dir or DEFAULT_ROOT
                settings['initial_skills'] = args.skill
            if subagents_enabled:
                settings['subagent_options'] = subagent_limits
            if memory_enabled:
                dataset = 'fixture' if source.startswith('fixture') else 'research'
                if args.memory_dataset and args.memory_dataset != dataset:
                    raise ValueError('Memory dataset must match the evidence source')
                settings['memory_options'] = dict(
                    db=args.memory_db or default_path(dataset), namespace=args.memory_namespace, dataset=dataset,
                    top_k=args.memory_top_k if args.memory_top_k is not None else 5,
                    budget=args.memory_budget if args.memory_budget is not None else 1500,
                    read_only=args.memory_read_only)
                settings['retrieval_options'] = retrieval_options
        if source == 'fixture-skills':
            defaults = {'context_window': 3500, 'reserve_output': 300, 'keep_recent_batches': 1, 'offload_chars': 2048}
        else:
            defaults = {}
        settings['context_options'] = defaults | settings.get('context_options', {}) | context_options
        if source == 'fixture':
            count = 3 if store else 2
            model, client_context = ResearchMock(count), nullcontext(FixtureClient(count))
        elif source == 'fixture-context':
            model, client_context = ContextDemoModel(), nullcontext(ContextDemoClient())
        elif source == 'fixture-skills':
            model, client_context = SkillDemoModel(), nullcontext(SkillDemoClient())
        elif source == 'fixture-subagents':
            model, client_context = DemoParentModel(), nullcontext(SubAgentDemoClient())
            settings['child_model_for'] = lambda role, _task: DemoWorkerModel(role)
        elif source in ('fixture-memory-a', 'fixture-memory-b'):
            stage = source[-1]
            model, client_context = MemoryDemoModel(stage), nullcontext(MemoryDemoClient(stage))
        elif source in ('arxiv', 'arxiv-mcp'):
            model = build_model()
            client_context = open_arxiv_mcp() if source == 'arxiv-mcp' else nullcontext(ArxivClient())
        else:
            raise ValueError(f'Unknown evidence source: {source}')
        with client_context as client:
            run = run_research(
                model, client, **settings, trace=args.trace, store=store, saved=saved,
                pause_after_batches=args.pause_after_batches,
            )
    except ResearchPaused as exc:
        print(f'Paused: {exc}. Checkpoint: {checkpoint_path}')
        return
    except KeyboardInterrupt:
        message = f' Resume from the latest checkpoint using --resume {checkpoint_path}.' if checkpoint_path else ''
        p.exit(130, 'Interrupted.' + message + '\n')
    except (RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
        p.exit(1, f'Research failed: {exc}\n')
    print('Report:', run/'report.md')
    print('Evidence:', run/'evidence.json')

if __name__ == '__main__':
    main()
