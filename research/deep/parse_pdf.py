"""Bounded text-layer PDF parser executed in a separate process."""
import json
import sys
import unicodedata
from pathlib import Path


def parse(path, max_pages):
    from pypdf import PdfReader

    reader = PdfReader(path)
    if reader.is_encrypted:
        raise ValueError('Encrypted PDF')
    count = len(reader.pages)
    if not 0 < count <= max_pages:
        raise ValueError('PDF exceeds the remaining page budget')
    pages = []
    remaining = 1_000_000
    for page in reader.pages:
        text = unicodedata.normalize('NFC', (page.extract_text() or '').replace('\r\n', '\n').replace('\r', '\n'))
        text = text.replace('\x00', '')
        remaining -= len(text)
        if remaining < 0:
            raise ValueError('Extracted text exceeds the size limit')
        pages.append(text)
    if sum(len(text.strip()) for text in pages) < 30:
        raise ValueError('No usable PDF text layer; the paper may be scanned')
    return pages


def main():
    try:
        import resource
    except ImportError:
        pass
    else:
        # Bound decompression and parsing on POSIX where this limit is supported.
        if hasattr(resource, 'RLIMIT_AS'):
            allowed = 1536 * 1024**2
            _, hard = resource.getrlimit(resource.RLIMIT_AS)
            soft = min(allowed, hard) if hard >= 0 else allowed
            resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
    try:
        text = json.dumps({'pages': parse(sys.argv[1], int(sys.argv[3]))}, ensure_ascii=False)
    except ValueError as exc:
        messages = {'Encrypted PDF', 'PDF exceeds the remaining page budget',
                    'Extracted text exceeds the size limit', 'No usable PDF text layer; the paper may be scanned'}
        text = json.dumps({'error': str(exc) if str(exc) in messages else 'PDF could not be parsed'})
    except Exception:
        text = json.dumps({'error': 'Damaged or unsupported PDF'})
    Path(sys.argv[2]).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
