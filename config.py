import json
import math
import os
from models.openai_adapter import OpenAIAdapter

def build_model():
    from dotenv import load_dotenv
    load_dotenv()
    settings = {name: os.getenv(name, '').strip() for name in ('OPENAI_API_KEY', 'OPENAI_MODEL')}
    missing = [name for name, value in settings.items() if not value]
    if missing:
        raise ValueError('Set ' + ' and '.join(missing) + ' in .env or the environment')
    try:
        timeout = float(os.getenv('OPENAI_TIMEOUT_SECONDS', '60'))
    except ValueError as exc:
        raise ValueError('OPENAI_TIMEOUT_SECONDS must be a positive finite number') from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('OPENAI_TIMEOUT_SECONDS must be a positive finite number')
    trust_env = os.getenv('OPENAI_TRUST_ENV', 'true').strip().lower()
    if trust_env not in ('true', 'false'):
        raise ValueError('OPENAI_TRUST_ENV must be true or false')

    try:
        # The OpenAI client retries only transient failures (429, 408/409, 5xx, timeouts, dropped connections).
        retries = int(os.getenv('OPENAI_MAX_RETRIES', '2'))
    except ValueError as exc:
        raise ValueError('OPENAI_MAX_RETRIES must be an integer from 0 to 5') from exc
    if not 0 <= retries <= 5:
        raise ValueError('OPENAI_MAX_RETRIES must be an integer from 0 to 5')

    from openai import OpenAI
    kwargs = dict(api_key=settings['OPENAI_API_KEY'], timeout=timeout, max_retries=retries)
    if os.getenv('OPENAI_BASE_URL'):
        kwargs['base_url'] = os.environ['OPENAI_BASE_URL']
    raw = os.getenv('OPENAI_EXTRA_BODY')
    extra = json.loads(raw) if raw else None
    if extra is not None and not isinstance(extra, dict):
        raise ValueError('OPENAI_EXTRA_BODY must be a JSON object')
    if extra and set(extra) & {'model','messages','tools','stream','tool_choice','n'}:
        raise ValueError('OPENAI_EXTRA_BODY may not override runtime protocol fields')
    if trust_env == 'false':
        from openai import DefaultHttpxClient
        kwargs['http_client'] = DefaultHttpxClient(trust_env=False, timeout=timeout)
    report_format = os.getenv('OPENAI_REPORT_FORMAT', 'prompt').strip().lower()
    return OpenAIAdapter(OpenAI(**kwargs), settings['OPENAI_MODEL'], extra, report_format=report_format)


def build_vision_model(text_model=None):
    name = os.getenv('RESEARCH_VISION_MODEL', '').strip()
    if not name:
        raise ValueError('Set RESEARCH_VISION_MODEL to an image-capable Chat Completions model in .env')
    overrides = {key: value for key, env in (('api_key', 'RESEARCH_VISION_API_KEY'),
                                            ('base_url', 'RESEARCH_VISION_BASE_URL'))
                 if (value := os.getenv(env, '').strip())}
    if text_model is not None:
        client = text_model.client.with_options(**overrides) if overrides else text_model.client
    else:
        from openai import OpenAI

        key = overrides.get('api_key') or os.getenv('OPENAI_API_KEY')
        if not key:
            raise ValueError('Set RESEARCH_VISION_API_KEY or OPENAI_API_KEY for the image-capable model.')
        client = OpenAI(api_key=key, base_url=overrides.get('base_url') or os.getenv('OPENAI_BASE_URL'), timeout=60)
    return OpenAIAdapter(client, name)
