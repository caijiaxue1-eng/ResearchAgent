from .models import AgentSpec


class AgentRegistry:
    def __init__(self, specs=()):
        self._specs = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: AgentSpec):
        if spec.name in self._specs:
            raise ValueError(f'Duplicate subagent role: {spec.name}')
        if not set(spec.initial_skills) <= set(spec.allowed_skills):
            raise ValueError(f'Initial skills exceed the allowed skills for {spec.name}')
        self._specs[spec.name] = spec

    def get(self, name):
        return self._specs.get(name)

    def catalog(self):
        return [{'name': spec.name, 'description': spec.description} for spec in self._specs.values()]
