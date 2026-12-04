"""Identity-only scope checks: no synthetic returns or training evidence."""
import json
from pathlib import Path
import pytest
from plot_paired_effects import select_scope


def planned_identities():
    directory=Path(__file__).resolve().parents[1]/'configs'/'full'
    return [{'config':json.loads(p.read_text())} for p in directory.glob('*.json')]


def test_full_requires_complete_manifest_identities():
    records=planned_identities()
    assert len(select_scope(records,[], 'full'))==48
    with pytest.raises(ValueError):
        select_scope(records[:-1],[], 'full')
    with pytest.raises(ValueError):
        select_scope(records,['unfinished'], 'full')


def test_partial_only_selects_complete_hopper_main_a():
    selected=select_scope(planned_identities(),['other groups pending'],'hopper-main-a')
    assert len(selected)==15
    assert {r['config']['env'] for r in selected}=={'Hopper-v4'}
    assert {r['config']['group'] for r in selected}=={'main_A'}
    with pytest.raises(ValueError):
        select_scope(selected[:-1],[], 'hopper-main-a')


def test_duplicate_seed_rejected():
    records=planned_identities()
    records[-1]=records[0]
    with pytest.raises(ValueError):
        select_scope(records,[], 'full')


def test_unknown_scope_rejected():
    with pytest.raises(ValueError):
        select_scope(planned_identities(),[], 'unrestricted')
