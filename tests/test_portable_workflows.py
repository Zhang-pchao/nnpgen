import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from nnpgen.train.paired_benchmark import parse_log, summarize
from nnpgen.analysis.water_compare import aggregate
from nnpgen.analysis.water_structure import minimum_image
from nnpgen.dataset.force_records import convert
from nnpgen.dataset.lmdb import write_force_lmdb, validate_lmdb, _decode_frame, _frame_key


def test_paired_speed_uses_selected_loop_and_rejects_incomplete_pairs(tmp_path):
    rows = []
    for model, seconds in [('reference', 10), ('candidate', 5)]:
        log = tmp_path / (model + '.log')
        log.write_text('Loop time of 99 on 1 procs for 100 steps with 6 atoms\n'
                       f'Loop time of {seconds} on 1 procs for 20000 steps with 6 atoms\n')
        rows.append(dict(pair='a', model=model, log=log.name, loop_index=1))
    path = tmp_path / 'manifest.json'
    spec = dict(baseline='reference', candidate='candidate', timestep_fs=0.25, runs=rows)
    path.write_text(json.dumps(spec))
    report = summarize(path)
    assert report['ratio_of_medians'] == 2
    assert report['summary']['reference']['ns_day']['median'] == pytest.approx(43.2)
    assert report['summary']['reference']['ms_step']['median'] == pytest.approx(0.5)
    spec['runs'].pop()
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='incomplete'):
        summarize(path)


@pytest.mark.parametrize('tail', ['ERROR: failed\n', ''])
def test_log_rejects_failed_or_zero_step_timing(tmp_path, tail):
    path = tmp_path / 'bad.log'
    path.write_text('Loop time of 1 on 1 procs for 0 steps with 3 atoms\n' + tail)
    with pytest.raises(ValueError):
        parse_log(path, 0, 0.25)


def test_triclinic_minimum_image_matches_lattice_search():
    from itertools import product
    cell = np.array([[3., 0, 0], [2.8, 1., 0], [0, 0, 4.]])
    delta = np.array([1.5, 0.49, 0.])
    candidates = delta - np.array(list(product(range(-3, 4), repeat=3))) @ cell
    expected = np.min(np.linalg.norm(candidates, axis=1))
    assert np.linalg.norm(minimum_image(delta, cell)) == pytest.approx(expected)


def test_arbitrary_water_groups_and_relative_feature_paths(tmp_path):
    for name in ('dataset-a', 'unseen-b'):
        np.savez(tmp_path / (name + '.npz'), nearest_oh=np.ones((2, 4)), state=[0, 1],
                 hb_edges=[1, 2], largest_component=[1, 2], n_oxygen=[2])
    manifest = tmp_path / 'tasks.tsv'
    manifest.write_text('group\tfeature_path\ndataset-a\tdataset-a.npz\nunseen-b\tunseen-b.npz\n')
    report = aggregate(manifest, tmp_path / 'report', plot=True)
    assert set(report) == {'dataset-a', 'unseen-b'}
    assert (tmp_path / 'report/oh_distribution_all.pdf').stat().st_size > 0
    text = (tmp_path / 'report/REPORT.md').read_text()
    assert 'unseen-b' in text and '64-water' not in text


def force_frame():
    return dict(atom_types=np.array([0, 1]), coords=np.zeros((2, 3)), cells=np.eye(3),
                forces=np.ones((2, 3)), atom_pref=np.array([[1.], [2.]]))


def test_force_only_records_roundtrip_and_checksum(tmp_path):
    lmdb = pytest.importorskip('lmdb')
    msgpack = pytest.importorskip('msgpack')
    frame = force_frame()
    np.savez(tmp_path / 'frame.npz', **frame)
    path = tmp_path / 'manifest.json'
    spec = dict(type_map=['C', 'N'], natoms=2, records=[dict(path='frame.npz', sha256=hashlib.sha256((tmp_path/'frame.npz').read_bytes()).hexdigest())])
    path.write_text(json.dumps(spec))
    output = tmp_path / 'forces.lmdb'
    assert convert(path, output)['valid']
    with lmdb.open(str(output), readonly=True, lock=False) as env, env.begin() as txn:
        restored = _decode_frame(txn.get(_frame_key(0)), msgpack)
        assert set(restored) == set(frame)
        for key in frame:
            np.testing.assert_array_equal(restored[key], frame[key])
    assert validate_lmdb(output, full=True)['valid']
    spec['records'][0]['sha256'] = '0'*64
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='checksum'):
        convert(path, tmp_path / 'bad.lmdb')
    assert not (tmp_path / 'bad.lmdb').exists()


@pytest.mark.parametrize('defect', ['nan', 'weights', 'energy', 'count', 'composition'])
def test_force_writer_rejects_invalid_labels_atomically(tmp_path, defect):
    pytest.importorskip('lmdb')
    frame = force_frame()
    count = 1
    frames = [frame]
    if defect == 'nan':
        frame['forces'][0, 0] = np.nan
    elif defect == 'weights':
        frame['atom_pref'][0, 0] = 0
    elif defect == 'energy':
        frame['energies'] = np.zeros(1)
    elif defect == 'count':
        count = 2
    else:
        second = force_frame()
        second['atom_types'][:] = 0
        frames.append(second)
        count = 2
    output = tmp_path / 'bad.lmdb'
    with pytest.raises(ValueError):
        write_force_lmdb(frames, output, ['C', 'N'], count, 2)
    assert not output.exists()
    assert not list(tmp_path.glob('.*.staging.*'))


def test_controller_pbs_policy_is_explicit_and_host_independent(tmp_path, monkeypatch):
    from nnpgen.dft import controller
    policy = tmp_path/'policy.json'
    policy.write_text(json.dumps({'nodes': {'compute-a': {'queue': 'batch', 'cores': 8},
        'compute-b': {'queue': 'batch', 'cores': 16}}, 'queue_order': ['batch'], 'reserve': {'batch': 1}}))
    monkeypatch.setattr(controller, '_PBS_POLICY', controller._load_pbs_policy(policy))
    monkeypatch.setattr(controller, '_ssh', lambda host, cmd:
        'compute-a free 0 0 0 0 0 0 0\ncompute-b free 0 0 0 0 0 0 0\nunlisted free 0 0 0 0 0 0 0\n')
    assert controller._collect_submit_slots('configured-host') == [dict(node='compute-b', state='free', tasks=0, queue='batch', cores=16)]
    monkeypatch.setattr(controller, '_PBS_POLICY', {})
    with pytest.raises(ValueError, match='pbs-policy'):
        controller._collect_submit_slots('configured-host')


def test_missing_template_does_not_invent_site_resources(tmp_path):
    from nnpgen.dft.pbs_template import parse_pbs_template, infer_requested_ncore
    assert infer_requested_ncore(parse_pbs_template(tmp_path/'missing.pbs')) is None
