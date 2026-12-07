"""Read a table from one physical PDF page and preserve its source coordinates."""
import json
import subprocess
import sys
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

from tools.registry import ToolExecutionError

PAGE_LIMIT = 6
TABLE_LIMIT = 12


def compact(text):
    return ' '.join(text.split())


def lookup_key(text):
    return normalize('NFKC', compact(text)).casefold()


def read_tables(raw, page_number):
    if find_spec('docling') is None:
        raise ToolExecutionError('TABLE_DEPENDENCY', 'Install requirements-tables.txt before using Docling.')
    with TemporaryDirectory() as folder:
        source = Path(folder) / 'paper.pdf'
        output = Path(folder) / 'tables.json'
        source.write_bytes(raw)
        try:
            process = subprocess.run(
                [sys.executable, '-m', __name__, str(source), str(page_number), str(output)],
                cwd=Path(__file__).resolve().parents[2],
                capture_output=True, timeout=120,
            )
        except subprocess.TimeoutExpired as exc:
            raise ToolExecutionError('TABLE_PARSE_TIMEOUT', 'Table extraction timed out on this page.') from exc
        if process.returncode or not output.is_file():
            raise ToolExecutionError(
                'TABLE_PARSE_FAILED', 'Docling could not read this page. Check the PDF and the local Docling models.'
            )
        return json.loads(output.read_text(encoding='utf-8'))


def page_view(page, table_number, row_start, row_count, row_query):
    tables = page['tables']
    result = {
        'paper_id': page['paper_id'], 'page_number': page['page_number'],
        'available_tables': [
            {'table_number': item['table_number'], 'caption': item['caption'], 'row_count': len(item['rows'])}
            for item in tables
        ],
        'tables_truncated': page['tables_truncated'],
        'selection': {'table_number': table_number, 'row_start': row_start,
                      'row_count': row_count, 'row_query': row_query},
    }
    table = next((item for item in tables if item['table_number'] == table_number), None)
    if table is None:
        return result | {'table': None, 'rows': [], 'more_rows': False}
    data = [row for row in table['rows'] if row['row'] not in table['header_rows'] and not row.get('section_header')]
    if row_query:
        key = lookup_key(row_query)
        data = [row for row in data if any(key in lookup_key(cell) for cell in row['cells'])]
    start = row_start - 1
    def visible(row):
        return {key: value for key, value in row.items() if key != 'cell_boxes'}

    return result | {
        'table': {key: value for key, value in table.items() if key != 'rows'}
        | {'headers': [visible(row) for row in table['rows'] if row['row'] in table['header_rows']]},
        'rows': [visible(row) for row in data[start:start + row_count]],
        'more_rows': len(data) > start + row_count,
    }


def cell_source(table, row_number, column_number):
    row = next((entry for entry in table['rows'] if entry['row'] == row_number), None)
    if (not row or row_number in table['header_rows'] or row.get('section_header')
            or not 2 <= column_number <= len(row['cells'])):
        raise ToolExecutionError('TABLE_CELL_UNKNOWN', 'Select a data row and its one-based value column.')
    value = row['cells'][column_number - 1]
    headings = [item['cells'][column_number - 1] for item in table['rows'] if item['row'] in table['header_rows']]
    headings = list(dict.fromkeys(heading for heading in headings if heading))
    labels = [row['cells'][i - 1] for i in row['label_columns'] if i < column_number and row['cells'][i - 1]]
    labels = list(dict.fromkeys(labels))
    if not (value and headings and labels):
        raise ToolExecutionError('TABLE_CELL_INCOMPLETE', 'The extracted cell needs a row label, column heading and value.')
    if value.count('±') > 1:
        raise ToolExecutionError('TABLE_CELL_AMBIGUOUS', 'Several estimates were extracted into one cell. Verify the original page.')
    return {
        'table_number': table['table_number'], 'row': row_number, 'column': column_number,
        'caption': table['caption'], 'row_labels': labels, 'column_headings': headings, 'value': value,
        'footnotes': table['footnotes'], 'table_bbox': table['bbox'],
        'cell_bbox': row['cell_boxes'][column_number - 1],
        'preceding_section_label': row.get('preceding_section_label', ''),
    }


def cell_excerpt(source):
    parts = [source['caption'], 'Row: ' + ' / '.join(source['row_labels']),
             'Column: ' + ' / '.join(source['column_headings']), 'Value: ' + source['value']]
    if source['preceding_section_label']:
        parts.append('Preceding section label (verify applicability): ' + source['preceding_section_label'])
    if source['footnotes']:
        parts.append('Table notes: ' + ' / '.join(source['footnotes']))
    return ' | '.join(part for part in parts if part)


def bbox_value(bbox):
    if bbox is None:
        return None
    return {'coordinates': [round(value, 3) for value in bbox.as_tuple()], 'origin': bbox.coord_origin.value}


def serialize_table(item, doc, number, page_number):
    provenance = next((entry for entry in item.prov if entry.page_no == page_number), None)
    if provenance is None or not (1 <= item.data.num_rows <= 100 and 2 <= item.data.num_cols <= 25):
        return None
    rows = []
    headers = []
    preceding_section_label = ''
    for number_in_table, cells in enumerate(item.data.grid, 1):
        if any(cell.column_header for cell in cells):
            headers.append(number_in_table)
        section = list(dict.fromkeys(compact(cell.text) for cell in cells if cell.row_section and cell.text.strip()))
        if section:
            preceding_section_label = ' / '.join(section)[:240]
        labels = [index for index, cell in enumerate(cells, 1) if cell.row_header]
        rows.append({
            'row': number_in_table,
            'cells': [compact(cell.text)[:240] for cell in cells],
            'cell_boxes': [bbox_value(cell.bbox) for cell in cells],
            'label_columns': labels or [1],
            'section_header': bool(section), 'preceding_section_label': preceding_section_label,
        })
    return {
        'table_number': number, 'caption': compact(item.caption_text(doc))[:600],
        'footnotes': [compact(ref.resolve(doc).text)[:400] for ref in item.footnotes[:5]],
        'bbox': bbox_value(provenance.bbox), 'header_rows': headers, 'rows': rows,
    }


def convert_page(path, page_number):
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import ConversionStatus, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(
        do_ocr=False, force_backend_text=True,
        accelerator_options=AcceleratorOptions(num_threads=2, device=AcceleratorDevice.CPU),
    )
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    result = converter.convert(path, page_range=(page_number, page_number))
    if result.status != ConversionStatus.SUCCESS:
        raise ValueError(f'Docling did not fully parse the requested page: {result.status}')
    return result.document


def parse_page(path, page_number):
    doc = convert_page(path, page_number)
    found = []
    for item in doc.tables:
        table = serialize_table(item, doc, len(found) + 1, page_number)
        if table is not None:
            found.append(table)
    return {
        'parser': 'docling-' + version('docling'),
        'tables': found[:TABLE_LIMIT],
        'tables_truncated': len(doc.tables) > min(len(found), TABLE_LIMIT),
    }


if __name__ == '__main__':
    pdf, page, output = sys.argv[1:]
    data = parse_page(Path(pdf), int(page))
    Path(output).write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
