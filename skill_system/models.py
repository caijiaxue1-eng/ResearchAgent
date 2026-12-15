from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SkillMetadata:
    name: str
    description: str
    path: Path
    version: str | None

    def catalog_entry(self):
        return {'name': self.name, 'description': self.description}


@dataclass(frozen=True)
class Skill:
    metadata: SkillMetadata
    instructions: str
    content_hash: str
