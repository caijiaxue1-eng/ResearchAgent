import re
import sys


_SECRET = re.compile(r'(sk-[A-Za-z0-9_\-]{6,}|Bearer\s+[A-Za-z0-9._\-]{6,}|api[_-]?key["\']?\s*[:=]\s*["\']?[A-Za-z0-9._\-]{6,})',
                     flags=re.I)


def sanitize_error_text(value, limit=240):
    """Return a short, single-line provider message without credentials."""
    text = ' '.join(str(value or '').split())
    text = _SECRET.sub('[已隐藏]', text)
    return text if len(text) <= limit else text[:limit - 1].rstrip() + '…'


class ModelAPIError(RuntimeError):
    """A model endpoint failure that later calls in the same run are expected to repeat.

    Research stages must not hide this error behind a degraded report: the run stops with
    a clear message and its checkpoint can be resumed after the configuration is fixed.
    """

    def __init__(self, message, *, kind, status=None, detail=None):
        super().__init__(message)
        self.kind, self.status, self.detail = kind, status, detail


def _provider_message(exc):
    body = getattr(exc, 'body', None)
    if isinstance(body, dict):
        error = body.get('error', body)
        if isinstance(error, dict):
            parts = [error.get(key) for key in ('code', 'type', 'message') if isinstance(error.get(key), str)]
            if parts:
                return sanitize_error_text(': '.join(dict.fromkeys(parts)))
        elif isinstance(error, str):
            return sanitize_error_text(error)
    message = getattr(exc, 'message', None)
    return sanitize_error_text(message) if message else None


_STATUS_KIND = {400: 'bad_request', 401: 'auth', 403: 'permission', 404: 'not_found', 408: 'timeout',
                413: 'too_large', 422: 'bad_request', 429: 'rate_limit'}


class OpenAIAdapter:
    def __init__(self, client, model, extra_body=None, *, report_format='prompt'):
        if report_format not in {'prompt', 'json_object', 'json_schema'}:
            raise ValueError('OPENAI_REPORT_FORMAT must be prompt, json_object, or json_schema')
        self.client, self.model, self.extra_body = client, model, extra_body
        self.report_format = report_format

    def response_format_for(self, response_type):
        if self.report_format == 'prompt':
            return None
        if self.report_format == 'json_object':
            return {'type': 'json_object'}
        return {
            'type': 'json_schema',
            'json_schema': {
                'name': response_type.__name__,
                'strict': True,
                'schema': response_type.model_json_schema(),
            },
        }

    def invoke(self, messages, tools, *, response_format=None):
        kwargs = {'model': self.model, 'messages': messages, 'stream': False}
        if tools:
            kwargs.update(tools=tools, tool_choice='auto')
        extra_body = self.extra_body
        if response_format is not None:
            kwargs['response_format'] = response_format
            if extra_body is not None:
                extra_body = {key: value for key, value in extra_body.items() if key != 'response_format'}
        if extra_body is not None:
            kwargs['extra_body'] = extra_body
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            if 'openai' not in sys.modules:
                raise
            from openai import APIConnectionError, APIStatusError, APITimeoutError

            if isinstance(exc, APITimeoutError):
                raise ModelAPIError('Model Chat Completions request timed out. Try --probe-model to check the connection.',
                                    kind='timeout') from exc
            if isinstance(exc, APIConnectionError):
                raise ModelAPIError('Could not connect to the model API. Check OPENAI_BASE_URL and the network route.',
                                    kind='connection') from exc
            if isinstance(exc, APIStatusError):
                status = exc.status_code
                detail = _provider_message(exc)
                kind = _STATUS_KIND.get(status, 'server' if status >= 500 else 'unknown')
                message = f'Model API returned HTTP {status}. Check the model provider configuration.'
                if detail:
                    message += f' Provider message: {detail}'
                raise ModelAPIError(message, kind=kind, status=status, detail=detail) from exc
            raise
        return response.model_dump(mode='json')
