"""Patient names: names from the data, default '<serial>-<dd/mm/yyyy>' names and their serials."""
import io
import zipfile
from datetime import date

import pandas as pd
import pytest

from mci_risk.adni_import import profile_rows
from mci_risk.naming import clean_name, default_name, names_from_archive, names_from_csv, serial_of
from mci_risk.store import PatientStore, ProfileRow


@pytest.fixture
def store(tmp_path):
    return PatientStore(tmp_path / 'profiles.sqlite')


def test_default_name_format_and_serial():
    assert default_name(1, date(2026, 11, 30)) == '1-30/11/2026'
    assert default_name(12, date(2026, 1, 5)) == '12-05/01/2026'
    assert serial_of('12-05/01/2026') == 12
    assert serial_of('Nguyen Van A') is None and serial_of(None) is None


def test_clean_name_drops_missing_codes():
    assert clean_name('  Tran   Thi B ') == 'Tran Thi B'
    assert clean_name('-4') == '' and clean_name('NA') == '' and clean_name(None) == ''


def test_names_from_csv_full_name_and_parts():
    full = io.StringIO('RID,VISCODE,PTNAME\n5,bl,Nguyen Van A\n6,bl,-4\n')
    assert names_from_csv(full) == {5: 'Nguyen Van A'}
    parts = io.StringIO('RID,PTFNAME,PTLNAME\n7,Anna,Smith\n')
    assert names_from_csv(parts) == {7: 'Anna Smith'}


def test_adni_item_columns_are_not_names():
    adas = io.StringIO('RID,Q5NAME1,Q5NAME2\n5,1,0\n')
    assert names_from_csv(adas) == {}


def test_names_from_archive_reads_any_table_with_a_name_column():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('export/PTDEMOG.csv', 'RID,PTGENDER,HO_TEN\n3,1,Le Van C\n')
        z.writestr('export/MMSE.csv', 'RID,MMSCORE\n3,27\n')
    with zipfile.ZipFile(buf) as z:
        assert names_from_archive(z) == {3: 'Le Van C'}


def test_unnamed_records_get_running_default_names(store):
    today = date.today().strftime('%d/%m/%Y')
    store.upsert([ProfileRow('Manual:a', '', '2026-01-01', '{}'), ProfileRow('Manual:b', 'Named', '2026-01-01', '{}'),
                  ProfileRow('Manual:c', '  ', '2026-01-01', '{}')])
    assert store.name_of('Manual:a') == f'1-{today}'
    assert store.name_of('Manual:b') == 'Named'
    assert store.name_of('Manual:c') == f'2-{today}'


def test_update_keeps_name_and_serials_never_repeat(store):
    store.upsert([ProfileRow('Manual:a', '', '2026-01-01', '{}'), ProfileRow('Manual:b', '', '2026-01-01', '{}')])
    first = store.name_of('Manual:b')
    store.upsert([ProfileRow('Manual:b', '', '2026-02-01', '{}')])          # update: name kept
    assert store.name_of('Manual:b') == first
    store.delete('Manual:b')
    store.upsert([ProfileRow('Manual:c', '', '2026-01-01', '{}')])
    assert serial_of(store.name_of('Manual:c')) == 3                         # 2 was issued before, not reused


def test_import_rows_use_names_from_data(store):
    frame = pd.DataFrame([dict(RID=1, t0=pd.Timestamp('2020-01-01')), dict(RID=2, t0=pd.Timestamp('2020-01-01'))])
    store.upsert(profile_rows(frame, 'ZIP', names={1: 'Pham Thi D'}))
    names = dict(zip(store.all().id, store.all().name, strict=True))
    assert names['ZIP:1:2020-01-01'] == 'Pham Thi D'
    assert serial_of(names['ZIP:2:2020-01-01']) == 1
