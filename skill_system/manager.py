from copy import deepcopy
from pathlib import Path

from tools.registry import ToolExecutionError
from .loader import SkillLoader, content_hash
from .registry import SkillRegistry


DEFAULT_ROOT = Path(__file__).resolve().parents[1] / 'skills'


class SkillManager:
    def __init__(self, root, *, allowed_names=None):
        self.root = Path(root).resolve()
        self.loader = SkillLoader()
        self.registry = None
        self.state = {}
        self.allowed_names = None if allowed_names is None else set(allowed_names)

    def bind(self, state):
        self.state = state
        if not state:
            registry = self.registry or SkillRegistry.discover(self.root, self.loader)
            installed = [item for item in registry.list_skills() if self.allowed_names is None
                         or item.name in self.allowed_names]
            state.update(catalog=[item.catalog_entry() for item in installed],
                         versions={item.name: item.version for item in installed},
                         active_skills={}, activation_history=[])
        for name, record in state['active_skills'].items():
            digest = content_hash(record['instructions'].encode('utf-8'))
            if digest != record['instructions_hash']:
                raise ValueError(f'Checkpoint skill instructions failed integrity check: {name}')

    def catalog(self):
        if self.state:
            return deepcopy(self.state['catalog'])
        if self.registry is None:
            self.registry = SkillRegistry.discover(self.root, self.loader)
        return [metadata.catalog_entry() for metadata in self.registry.list_skills()
                if self.allowed_names is None or metadata.name in self.allowed_names]

    def activate(self, name, *, batch):
        active = self.state['active_skills']
        if name in active:
            return {'name': name, 'status': 'already_active'}
        entry = next((entry for entry in self.state['catalog'] if entry['name'] == name), None)
        if entry is None:
            raise ToolExecutionError('SKILL_UNKNOWN', 'Skill is not in the task catalog')
        try:
            metadata = self.loader.load_metadata(self.root / name / 'SKILL.md')
            if metadata.catalog_entry() != entry or metadata.version != self.state['versions'][name]:
                raise ValueError(f'Skill metadata changed since discovery: {name}')
            skill = self.loader.load_skill(metadata)
            resources = self.loader.resources(metadata.path.parent)
        except (OSError, ValueError) as exc:
            raise ToolExecutionError('SKILL_LOAD_ERROR', str(exc)) from exc
        active[name] = {'version': metadata.version, 'content_hash': skill.content_hash,
                        'instructions': skill.instructions,
                        'instructions_hash': content_hash(skill.instructions.encode('utf-8')), 'resources': resources}
        self.state['activation_history'].append({'name': name, 'batch': batch})
        return {'name': name, 'status': 'activated', 'resources': list(resources)}

    def read_resource(self, name, path, offset, limit):
        skill = self.state['active_skills'].get(name)
        if skill is None:
            raise ToolExecutionError('SKILL_NOT_ACTIVE', 'Activate the skill before reading its resources')
        if path not in skill['resources']:
            raise ToolExecutionError('SKILL_RESOURCE_DENIED', 'Resource is not in the activated skill manifest')
        try:
            text = self.loader.read_resource(self.root / name, path, skill['resources'][path])
        except (ValueError, OSError) as exc:
            raise ToolExecutionError('SKILL_RESOURCE_ERROR', str(exc)) from exc
        if offset > len(text):
            raise ToolExecutionError('SKILL_RESOURCE_OFFSET', 'Offset exceeds the resource length')
        end = min(offset + limit, len(text))
        return {'name': name, 'path': path, 'text': text[offset:end], 'total_chars': len(text),
                'next_offset': end if end < len(text) else None}

    def context(self):
        return {'catalog': self.catalog(), 'active_skills': {
            name: {'instructions': skill['instructions'], 'resources': list(skill['resources'])}
            for name, skill in self.state['active_skills'].items()}}
