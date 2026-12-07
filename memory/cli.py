"""Configure task memory and inspect or maintain stored records."""
import json
from pathlib import Path

from retrieval.config import build_retriever, options_for
from .store import MemoryStore


def default_path(dataset):
    filename = 'fixture-demo.sqlite' if dataset == 'fixture' else 'research.sqlite'
    return Path('workspace/memory') / filename


def add_memory_arguments(parser, commands):
    options = parser.add_argument_group('Memory store')
    options.add_argument('--enable-memory', action='store_true', help='Enable memory for this research task')
    options.add_argument('--memory-top-k', type=int, help='Maximum automatic recall results (default: 5)')
    options.add_argument('--memory-budget', type=int, help='Automatic recall token budget (default: 1500, 0 disables recall)')
    options.add_argument('--memory-read-only', action='store_true', help='Retrieve memories without committing this task')
    options.add_argument('--include-inactive', action='store_true', help='Include superseded and invalidated records in CLI listings')
    options.add_argument('--confirm-delete', action='store_true', help='Confirm permanent deletion from the store')
    options.add_argument('--memory-db', type=Path, help='SQLite memory database path')
    options.add_argument('--memory-namespace', default='research', help='Project namespace within the database')
    options.add_argument('--memory-dataset', choices=('research', 'fixture'), help='Dataset stored in the SQLite file')
    options.add_argument('--memory-type', choices=('semantic', 'episodic', 'procedural'), help='Filter memory collections')
    commands.add_argument('--list-memories', action='store_true', help='List active memories in one namespace')
    commands.add_argument('--search-memory', metavar='QUERY', help='Search memory titles, bodies, tags and payload fields')
    commands.add_argument('--show-memory', metavar='ID', help='Inspect one memory and its stored sources')
    commands.add_argument('--invalidate-memory', metavar='ID', help='Hide an inactive or unreliable record from agents')
    commands.add_argument('--supersede-memory', metavar='ID', help='Mark an outdated record as superseded')
    commands.add_argument('--delete-memory', metavar='ID', help='Permanently delete a record; requires --confirm-delete')
    commands.add_argument('--demo-memory-task', choices=('a', 'b'), help='Run one task in the two-session offline memory demo')
    commands.add_argument('--demo-memory', action='store_true', help='Seed a separate database of synthetic memory records')


def memory_command(args):
    return any((args.list_memories, args.search_memory is not None, args.show_memory, args.demo_memory,
                args.invalidate_memory, args.supersede_memory, args.delete_memory))


def run_memory_command(args):
    if args.demo_memory and args.memory_dataset not in (None, 'fixture'):
        raise ValueError('The offline memory demo requires the fixture dataset')
    if (args.memory_type or args.include_inactive) and not (args.list_memories or args.search_memory is not None):
        raise ValueError('--memory-type and --include-inactive apply to list and search')
    if bool(args.delete_memory) != args.confirm_delete:
        raise ValueError('--delete-memory requires --confirm-delete')
    dataset = args.memory_dataset or ('fixture' if args.demo_memory else 'research')
    path = args.memory_db or default_path(dataset)
    ranked_search = bool((args.search_memory or '').strip()) and not args.include_inactive
    retriever = build_retriever(**options_for(args)) if ranked_search else None
    store = MemoryStore(path, namespace=args.memory_namespace, dataset=dataset, retriever=retriever)
    if args.demo_memory:
        from research.memory_demo import run_demo

        committed = run_demo(store)
        result = _collection(store.search(), store)
        result.update(database=str(store.path), committed=committed)
    elif args.invalidate_memory or args.supersede_memory or args.delete_memory:
        store.check()
        if args.delete_memory:
            store.delete(args.delete_memory)
            result = {'memory_id': args.delete_memory, 'deleted': True}
        else:
            status = 'invalidated' if args.invalidate_memory else 'superseded'
            memory_id = args.invalidate_memory or args.supersede_memory
            result = {'memory_id': memory_id, 'status': status, 'changed': store.set_status(memory_id, status)}
    elif args.show_memory is not None:
        record = store.get(args.show_memory)
        if record is None:
            raise ValueError('Memory not found in this namespace')
        result = {'dataset': dataset, 'record': record.model_dump(), 'events': store.events(record.memory_id)}
    else:
        query = args.search_memory or ''
        if ranked_search:
            store.check()
            records = store.ranked(query, memory_type=args.memory_type, limit=20)
        else:
            records = store.search(query, memory_type=args.memory_type, include_inactive=args.include_inactive)
        result = _collection(records, store)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _collection(records, store):
    return {'dataset': store.dataset, 'namespace': store.namespace, 'count': len(records), 'memories': [
        {'memory_id': record.memory_id, 'memory_type': record.payload.memory_type, 'title': record.title,
         'status': record.status, 'observation_count': record.observation_count} for record in records]}
