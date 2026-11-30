"""Display names of patients.

A name found in the imported data is shown as is. Otherwise the patient gets a default name
"<serial>-<dd/mm/yyyy>": a running number per patient store and the day the record was added (e.g. 1-30/11/2026).
ADNI tables carry no names, so ADNI imports normally get default names; a site export that adds a name column
(PTNAME, NAME, FULLNAME, HO_TEN, ... or first/last name columns) to any table with RID keeps its names.
"""
import csv
import io
import re
from datetime import date

# exact column names (case-insensitive) holding a full name; ADAS item columns such as Q5NAME1 are not matched
FULL_NAME_COLUMNS = ('PTNAME', 'PTFULLNAME', 'NAME', 'FULLNAME', 'FULL_NAME', 'PATIENTNAME', 'PATIENT_NAME',
                     'HOTEN', 'HO_TEN', 'HOVATEN', 'HO_VA_TEN', 'TENBENHNHAN', 'TEN_BENH_NHAN')
NAME_PARTS = (('PTFNAME', 'PTLNAME'), ('FIRSTNAME', 'LASTNAME'), ('FIRST_NAME', 'LAST_NAME'))
_MISSING = {'', '-1', '-4', 'NA', 'N/A', 'NAN', 'NONE', 'NULL'}   # ADNI codes -1/-4 mean "not available"
_DATE_FORMAT = '%d/%m/%Y'
_DEFAULT_NAME = re.compile(r'^(\d+)-\d{2}/\d{2}/\d{4}$')


def default_name(serial: int, day: date | None = None) -> str:
    """'<serial>-<dd/mm/yyyy>' with today's date unless `day` is given."""
    return f'{int(serial)}-{(day or date.today()).strftime(_DATE_FORMAT)}'


def serial_of(name: str | None) -> int | None:
    """Serial number of a default name, None for any other name."""
    m = _DEFAULT_NAME.match((name or '').strip())
    return int(m.group(1)) if m else None


def clean_name(value) -> str:
    """Trimmed name, or '' when the value is empty or a missing-data code."""
    text = re.sub(r'\s+', ' ', str(value or '')).strip()
    return '' if text.upper() in _MISSING else text


def _name_columns(header):
    upper = {h.strip().upper(): i for i, h in enumerate(header)}
    full = [upper[c] for c in FULL_NAME_COLUMNS if c in upper]
    if full:
        return full[:1]
    for first, last in NAME_PARTS:
        if first in upper and last in upper:
            return [upper[first], upper[last]]
    return []


def names_from_csv(text_stream) -> dict[int, str]:
    """RID -> name from one CSV (empty when the table has no RID or no name column); the last non-empty name wins."""
    reader = csv.reader(text_stream)
    header = next(reader, None)
    if not header:
        return {}
    upper = [h.strip().upper() for h in header]
    if 'RID' not in upper:
        return {}
    cols = _name_columns(header)
    if not cols:
        return {}
    rid_col, names = upper.index('RID'), {}
    for row in reader:
        try:
            rid = int(float(row[rid_col]))
        except (ValueError, IndexError):
            continue
        name = clean_name(' '.join(clean_name(row[c]) for c in cols if c < len(row)))
        if name:
            names[rid] = name
    return names


def names_from_archive(archive) -> dict[int, str]:
    """RID -> name from every CSV in an open ZipFile that has a RID column and a name column."""
    names: dict[int, str] = {}
    for info in archive.infolist():
        if info.is_dir() or not info.filename.lower().endswith('.csv'):
            continue
        with archive.open(info) as raw:
            first = raw.readline().decode('latin1')
            if not _name_columns(next(csv.reader([first]), [])):
                continue          # header has no name column: skip the table without reading it
        with archive.open(info) as raw:
            names.update(names_from_csv(io.TextIOWrapper(raw, encoding='utf-8', errors='replace', newline='')))
    return names
