import inspect
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, get_type_hints
from pydantic import ConfigDict, ValidationError, create_model

from models.openai_adapter import ModelAPIError

def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def validate_tool_name(name):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', name):
        raise ValueError(f'Invalid tool name: {name}')


class ToolExecutionError(RuntimeError):
    """A tool failure with an explicitly model-safe message."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass
class RegisteredTool:
    schema: dict
    execute: Callable[[dict], object]


class InvalidArguments(ValueError):
    def __init__(self, details):
        self.details = details


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, RegisteredTool] = {}

    def _check_new_name(self, name):
        validate_tool_name(name)
        if name in self._tools:
            raise ValueError(f'Duplicate tool: {name}')

    def tool(self, func):
        """Decorator: register once, return the original function."""
        name = func.__name__
        self._check_new_name(name)
        if inspect.iscoroutinefunction(func) or inspect.isgeneratorfunction(func) or inspect.isasyncgenfunction(func):
            raise TypeError('Only synchronous regular functions are supported')
        description = inspect.getdoc(func)
        if not description:
            raise ValueError(f'Tool {name} needs a docstring')
        hints = get_type_hints(func, include_extras=True)
        fields = {}
        for param in inspect.signature(func).parameters.values():
            if param.kind not in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
                raise TypeError(f'Unsupported parameter kind: {param.name}')
            if param.name not in hints:
                raise TypeError(f'Missing type annotation: {param.name}')
            default = ... if param.default is inspect.Parameter.empty else param.default
            fields[param.name] = (hints[param.name], default)
        model = create_model(f'{name}_Args', __config__=ConfigDict(extra='forbid', strict=True, validate_default=True), **fields)
        schema = {'type':'function', 'function':{'name':name, 'description':description,
                                               'parameters':model.model_json_schema()}}

        def execute(args):
            try:
                validated = model.model_validate(args)
            except ValidationError as exc:
                raise InvalidArguments(exc.errors(include_url=False, include_context=False, include_input=False)) from exc
            # Preserve typed Python objects rather than recursively serializing them.
            kwargs = {key: getattr(validated, key) for key in model.model_fields}
            return func(**kwargs)

        self._tools[name] = RegisteredTool(schema, execute)
        return func

    def register_external(self, *, name, schema, executor):
        self._check_new_name(name)
        from jsonschema.exceptions import SchemaError
        from jsonschema.validators import Draft202012Validator, validator_for
        from referencing import Registry

        schema = deepcopy(schema)
        definition = schema.get('function', {})
        parameters = definition.get('parameters')
        if (schema.get('type') != 'function' or definition.get('name') != name
                or not isinstance(parameters, dict) or parameters.get('type') != 'object'):
            raise ValueError(f'Invalid function schema for external tool: {name}')
        validator_type = validator_for(parameters, default=None) if '$schema' in parameters else Draft202012Validator
        if validator_type is None:
            raise ValueError(f'Unsupported JSON Schema dialect for external tool: {name}')
        try:
            validator_type.check_schema(parameters)
        except SchemaError as exc:
            raise ValueError(f'Invalid JSON Schema for external tool: {name}') from exc
        # The registry resolves embedded references without fetching schemas over the network.
        validator = validator_type(parameters, registry=Registry())

        def execute(args):
            error = next(validator.iter_errors(args), None)
            if error is not None:
                raise InvalidArguments([{'type': error.validator, 'loc': list(error.absolute_path),
                                         'msg': 'Arguments do not match the MCP tool input schema'}])
            return executor(args)

        self._tools[name] = RegisteredTool(schema, execute)

    def schemas(self):
        return [deepcopy(t.schema) for t in self._tools.values()]

    def execute(self, name, raw_arguments):
        """Return a JSON-serializable result envelope; never eval model text."""
        if name not in self._tools:
            return {'ok':False, 'error':{'code':'UNKNOWN_TOOL', 'message':f'Unknown tool: {name}'}}
        tool = self._tools[name]
        try:
            def invalid_constant(value):
                raise ValueError(f'Invalid JSON constant: {value}')
            args = json.loads(raw_arguments, parse_constant=invalid_constant)
            if not isinstance(args, dict):
                raise ValueError('Arguments must be a JSON object')
        except (ValueError, TypeError, RecursionError):
            return {'ok':False, 'error':{'code':'INVALID_JSON','message':'Arguments must be a valid JSON object'}}
        try:
            result = tool.execute(args)
            dump(result)  # check the result can be sent to the LLM
            return {'ok':True,'result':result}
        except InvalidArguments as exc:
            return {'ok': False, 'error': {'code': 'INVALID_ARGUMENTS', 'details': exc.details}}
        except ToolExecutionError as exc:
            return {'ok': False, 'error': {'code': exc.code, 'message': str(exc)}}
        except ModelAPIError:
            # A broken model endpoint must stop the run (resumable) instead of becoming a tool error.
            raise
        except Exception:
            # Avoid leaking arbitrary exception details or secrets to the model.
            return {'ok':False,'error':{'code':'TOOL_EXECUTION_ERROR','message':'Tool failed or returned a non-JSON result'}}
