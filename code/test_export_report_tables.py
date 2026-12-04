"""Formatting and label rejection checks; no synthetic experiment results."""
from pathlib import Path
import pytest
from export_report_tables import rounded, export


def test_half_up_rounding_and_negative_zero():
    assert rounded(2.5)=='3'
    assert rounded(-2.5)=='-3'
    assert rounded(-0.001,2)=='0.00'
    assert rounded(1.25,1)=='1.3'


def test_label_injection_rejected_before_data_access(tmp_path):
    with pytest.raises(ValueError,match='label'):
        export(Path('unused'),Path('unused'),tmp_path/'out',label_prefix=r'x}\input{bad')
    assert not (tmp_path/'out').exists()


def test_existing_table_directory_not_overwritten(tmp_path):
    with pytest.raises(FileExistsError):
        export(Path('unused'),Path('unused'),tmp_path)
