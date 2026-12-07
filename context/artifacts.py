"""Local storage for exact tool results, with scoped, bounded model reads."""
import hashlib
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

from pydantic import Field

from tools.registry import ToolExecutionError, ToolRegistry


ARTIFACT_ID = r'^artifact_[0-9a-f]{64}$'
READ_TOOL = 'read_artifact'
PREVIEW_CHARS = 320


class ArtifactStore:
    def __init__(self, root):
        self.root = Path(root)

    def put(self, text):
        data = text.encode('utf-8')
        artifact_id = 'artifact_' + hashlib.sha256(data).hexdigest()
        path = self.root / (artifact_id + '.txt')
        self.root.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            temporary = NamedTemporaryFile(dir=self.root, delete=False)
            temporary_path = Path(temporary.name)
            try:
                with temporary:
                    temporary.write(data)
                os.replace(temporary_path, path)
            finally:
                temporary_path.unlink(missing_ok=True)
        return {'artifact_id': artifact_id, 'format': 'json', 'total_chars': len(text),
                'preview': text[:PREVIEW_CHARS], 'truncated': True}

    def open_chunk(self, artifact_id, offset, limit):
        if not re.fullmatch(ARTIFACT_ID, artifact_id):
            raise ToolExecutionError('ARTIFACT_UNKNOWN', 'This artifact is not available in the current session')
        path = self.root / (artifact_id + '.txt')
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ToolExecutionError('ARTIFACT_UNAVAILABLE', 'The saved artifact file could not be opened') from exc
        if 'artifact_' + hashlib.sha256(data).hexdigest() != artifact_id:
            raise ToolExecutionError('ARTIFACT_CORRUPT', 'The saved artifact content did not pass its integrity check')
        text = data.decode('utf-8')
        if offset > len(text):
            raise ToolExecutionError('ARTIFACT_BAD_OFFSET', 'Offset is greater than total_chars')
        chunk = text[offset:offset + limit]
        end = offset + len(chunk)
        return {'artifact_id': artifact_id, 'offset': offset, 'text': chunk, 'total_chars': len(text),
                'next_offset': end if end < len(text) else None}

    def reader_registry(self, offsets):
        registry = ToolRegistry()

        @registry.tool
        def read_artifact(artifact_id: Annotated[str, Field(pattern=ARTIFACT_ID)],
                          offset: Annotated[int, Field(ge=0)] = 0,
                          limit: Annotated[int, Field(ge=1, le=4000)] = 1200) -> dict:
            """Read a chunk of a saved tool result. Offsets are Unicode characters; continue at next_offset."""
            if not any(ref['artifact_id'] == artifact_id for ref in offsets.values()):
                raise ToolExecutionError('ARTIFACT_UNKNOWN', 'This artifact is not available in the current session')
            return self.open_chunk(artifact_id, offset, limit)

        return registry
