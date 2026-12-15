from .loader import SkillLoader


class SkillRegistry:
    def __init__(self):
        self._skills = {}

    @classmethod
    def discover(cls, root, loader: SkillLoader):
        registry = cls()
        for item in loader.discover(root):
            registry.register(item)
        return registry

    def register(self, metadata):
        if metadata.name in self._skills:
            raise ValueError(f'Duplicate skill: {metadata.name}')
        self._skills[metadata.name] = metadata

    def get(self, name):
        return self._skills.get(name)

    def list_skills(self):
        return list(self._skills.values())
