"""Discover and read trusted local packages in the Agent Skills format."""
import hashlib
import re
from pathlib import Path, PureWindowsPath

from .models import Skill, SkillMetadata


SKILL_NAME = r'^[a-z0-9]+(?:-[a-z0-9]+)*$'
MAX_SKILL_BYTES = 64_000
MAX_FRONTMATTER_BYTES = 16_000
MAX_RESOURCE_BYTES = 100_000
TEXT_EXTENSIONS = {'.md', '.txt', '.csv', '.tsv', '.json', '.yaml', '.yml'}


def bounded_read(path, limit):
    with path.open('rb') as handle:
        content = handle.read(limit + 1)
    if len(content) > limit:
        raise ValueError(f'File exceeds the {limit}-byte limit: {path.name}')
    return content


def content_hash(content):
    return hashlib.sha256(content).hexdigest()


def frontmatter(lines):
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError('Install project dependencies with python -m pip install -r requirements.txt') from exc

    if lines.readline(MAX_FRONTMATTER_BYTES + 1).strip() != b'---':
        raise ValueError('SKILL.md must start with YAML frontmatter')
    raw = bytearray()
    while line := lines.readline(MAX_FRONTMATTER_BYTES + 1):
        if line.strip() == b'---':
            break
        raw.extend(line)
        if len(raw) > MAX_FRONTMATTER_BYTES:
            raise ValueError('Skill frontmatter is too large')
    else:
        raise ValueError('Missing closing YAML frontmatter delimiter')
    try:
        fields = yaml.safe_load(raw.decode('utf-8'))
    except yaml.YAMLError as exc:
        raise ValueError('Invalid YAML frontmatter') from exc
    if not isinstance(fields, dict):
        raise ValueError('Skill frontmatter must be a mapping')
    return fields


def metadata_from_fields(path, fields):
    name, description = fields.get('name'), fields.get('description')
    if not isinstance(name, str) or len(name) > 64 or not re.fullmatch(SKILL_NAME, name):
        raise ValueError('Invalid skill name')
    if path.parent.name != name:
        raise ValueError('Skill name must match its directory')
    if not isinstance(description, str) or not description.strip() or len(description) > 1024:
        raise ValueError('Skill description must be between 1 and 1024 characters')
    extra = fields.get('metadata', {})
    if not isinstance(extra, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in extra.items()):
        raise ValueError('Skill metadata must map strings to strings')
    for key in ('license', 'compatibility', 'allowed-tools'):
        if key in fields and not isinstance(fields[key], str):
            raise ValueError(f'{key} must be a string')
    if len(fields.get('compatibility', '')) > 500:
        raise ValueError('Skill compatibility is too long')
    return SkillMetadata(name, description.strip(), path, extra.get('version'))


class SkillLoader:
    def discover(self, root):
        root = Path(root).resolve(strict=True)
        if not root.is_dir():
            raise ValueError('Skills root must be a directory')
        for folder in sorted(root.iterdir()):
            if folder.name.startswith('.') or not folder.is_dir():
                continue
            path = folder / 'SKILL.md'
            if path.is_file():
                if folder.is_symlink() or path.is_symlink():
                    raise ValueError(f'Symlinked skill is unsupported: {folder.name}')
                yield self.load_metadata(path)

    def load_metadata(self, path):
        if path.resolve() != path or path.is_symlink():
            raise ValueError('Skill path must remain inside its discovered directory')
        if path.stat().st_size > MAX_SKILL_BYTES:
            raise ValueError(f'SKILL.md is too large: {path.parent.name}')
        with path.open('rb') as handle:
            return metadata_from_fields(path, frontmatter(handle))

    def load_skill(self, metadata):
        from io import BytesIO

        path = metadata.path
        if path.is_symlink() or path.parent.is_symlink() or path.resolve() != path:
            raise ValueError('Skill path changed after discovery')
        raw = bounded_read(path, MAX_SKILL_BYTES)
        stream = BytesIO(raw)
        if metadata_from_fields(path, frontmatter(stream)) != metadata:
            raise ValueError(f'Skill metadata changed since discovery: {metadata.name}')
        instructions = stream.read().decode('utf-8').strip()
        if not instructions:
            raise ValueError(f'Skill instructions are empty: {metadata.name}')
        return Skill(metadata, instructions, content_hash(raw))

    def resources(self, folder):
        if folder.resolve() != folder:
            raise ValueError('Skill resource directory changed')
        hashes = {}
        for name in ('references', 'assets'):
            directory = folder / name
            if directory.is_symlink():
                continue
            for path in sorted(directory.rglob('*')):
                rel = path.relative_to(folder).as_posix()
                if path.is_file() and path.suffix.lower() in TEXT_EXTENSIONS and not any(
                        part.startswith('.') for part in path.relative_to(folder).parts):
                    if path.resolve() != path or path.stat().st_size > MAX_RESOURCE_BYTES:
                        continue
                    hashes[rel] = content_hash(bounded_read(path, MAX_RESOURCE_BYTES))
        return hashes

    def read_resource(self, folder, relative_path, expected_hash):
        parts = relative_path.split('/')
        if (len(parts) < 2 or parts[0] not in ('references', 'assets') or '\\' in relative_path
                or any(not part or part.startswith('.') or ':' in part for part in parts)
                or PureWindowsPath(relative_path).is_absolute()):
            raise ValueError('Use a relative path inside references/ or assets/')
        path = folder.joinpath(*parts)
        if path.suffix.lower() not in TEXT_EXTENSIONS or path.resolve() != path or not path.is_file():
            raise ValueError('Skill resource is unavailable')
        raw = bounded_read(path, MAX_RESOURCE_BYTES)
        if content_hash(raw) != expected_hash:
            raise ValueError('Skill resource changed since activation')
        text = raw.decode('utf-8')
        if '\x00' in text:
            raise ValueError('Skill resources must be text')
        return text
