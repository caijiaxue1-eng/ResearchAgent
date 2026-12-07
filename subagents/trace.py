"""Bounded projections of operational inputs and outputs for the workbench."""
import json
import re

SECRET_FIELDS = re.compile(r'(^|_)(authorization|api_key|access_token|refresh_token|password|secret|cookie)(_|$)', re.I)
SECRET_TEXT = re.compile(
    r'(?i)\b(?:Bearer\s+[^\s,;"\x27]+|sk-[A-Za-z0-9_-]{8,}|'
    r'(?:api[_ -]?key|access[_ -]?token|refresh[_ -]?token|password)\s*[:=]\s*[^\s,;"\x27]+)'
)
OMIT_FIELDS = {'image_url', 'image_base64', 'system_prompt', 'reasoning_content'}


def preview(value):
    remaining = 4600

    def clip(item, depth):
        nonlocal remaining
        if remaining <= 0 or depth > 6:
            return '…（内容已截取）'
        if isinstance(item, str):
            clean = SECRET_TEXT.sub('[已隐藏]', item)
            limit = min(remaining, 1700)
            remaining -= len(clean[:limit]) + 6
            return clean[:limit] + ('…（内容已截取）' if len(clean) > limit else '')
        if isinstance(item, dict):
            fields = {}
            for key, val in item.items():
                if key in OMIT_FIELDS or SECRET_FIELDS.search(key):
                    continue
                if remaining <= 0:
                    fields['…'] = '其余字段已截取'
                    break
                remaining -= len(key) + 6
                fields[key] = clip(val, depth + 1)
            return fields
        if isinstance(item, (list, tuple)):
            rows = []
            for val in item:
                if remaining <= 0 or len(rows) >= 12:
                    rows.append(f'…（其余 {len(item) - len(rows)} 项）')
                    break
                remaining -= 4
                rows.append(clip(val, depth + 1))
            return rows
        remaining -= 8
        return item

    return clip(value, 0)


def arguments_preview(raw):
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError):
            return {'格式': '无法解析的 JSON', '文本': preview(raw)}
    return preview(raw)
