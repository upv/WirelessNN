"""Scientific edge cases, artifact integrity, and leakage controls."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from wp_study.core import DEFAULT, config, plan, search, wilson, write_json
from wp_study.__main__ import initialize, lock, merge
from wp_study.models import train


def settings(**overrides):
    return {**copy.deepcopy(DEFAULT), **overrides}


def probe_curve(snr):
    p = 1/(1+np.exp(snr))
    return dict(errors_per_ue=[round(100000*p)], blocks_per_ue=[100000])


def test_known_bler_crossing():
    result = search(probe_curve, settings(snr_min=-10., snr_max=10., snr_tolerance=.1))
    assert result['status'] == 'measured'
    assert abs(result['wp_snr_db']-np.log(9)) < .02
    assert result['wp_interval_db'][0] < np.log(9) < result['wp_interval_db'][1]


@pytest.mark.parametrize('errors,status', [(0,'below_range'), (100000,'above_range')])
def test_censoring_never_creates_label(errors, status):
    result = search(lambda _: dict(errors_per_ue=[errors], blocks_per_ue=[100000]), settings())
    assert result['status'] == status
    assert result['wp_snr_db'] is None


def test_zero_errors_small_sample_is_uncertain():
    result = search(lambda _: dict(errors_per_ue=[0], blocks_per_ue=[8]), settings())
    assert result['status'] == 'uncertain'
    assert wilson(0, 8)[1] > .1


def test_plan_reuses_channels_across_mcs_and_csi():
    cfg = settings(modulations=['qpsk', 'qam16'], scenarios=['1UE1L', '1UE2L', '2UE4L'])
    rows = plan(cfg)
    assert len({r['id'] for r in rows}) == len(rows)
    groups = {r['channel_id'] for r in rows}
    assert len(groups)*4 == len(rows)
    assert rows == plan(cfg)
    shards = [{r['id'] for r in rows if int(r['channel_id'], 16)%3 == k} for k in range(3)]
    assert len(set.union(*shards)) == len(rows)
    assert not shards[0] & shards[1]


def test_configuration_conflict_and_lock(tmp_path):
    cfg = settings()
    initialize(tmp_path, cfg)
    with pytest.raises(ValueError):
        initialize(tmp_path, settings(blocks_per_ue=10))
    with lock(tmp_path):
        with pytest.raises(RuntimeError):
            with lock(tmp_path):
                pass
    assert not (tmp_path/'.writer.lock').exists()


def test_merge_rejects_foreign_config(tmp_path):
    src, dst = tmp_path/'src', tmp_path/'dst'
    src.mkdir(); dst.mkdir()
    initialize(src, settings(seed=9))
    initialize(dst, settings())
    with pytest.raises(ValueError):
        merge(dst, [src], settings())


def test_training_is_grouped_and_excludes_censored(tmp_path):
    cfg = settings(drops_per_cell=40, modulations=['qpsk','qam16'], estimators=['perfect'], train_min_samples=10)
    rng = np.random.default_rng(42)
    rows = plan(cfg)
    for i, row in enumerate(rows):
        features = dict(rms_delay_ns_mean=10+i, rms_delay_ns_max=20+i, freq_corr=.8, time_corr=.9,
                        condition_db=float(i%7), minimum_gain_db=2., power_variation=.3)
        record = dict(row, status='measured', wp_snr_db=float(2 + .01*i + rng.normal(0,.01)),
                      channel_sha256='test-only', features=features, wp_interval_db=[1.,3.],
                      points=[dict(snr_db=2., bler=.1, interval=[.05,.15])])
        write_json(tmp_path/'results'/f'{row["id"]}.json', record)
    excluded = {**record, 'id':'excluded', 'status':'above_range', 'wp_snr_db':None}
    write_json(tmp_path/'results'/'excluded.json', excluded)
    metrics = train(tmp_path, cfg)['perfect']
    assert metrics['status'] == 'trained'
    assert metrics['samples'] == len(rows)
    by_id = {r['id']:r['channel_id'] for r in rows}
    assert not {by_id[i] for i in metrics['training_ids']} & {by_id[i] for i in metrics['holdout_ids']}
    assert metrics['test_mae_db'] < .5
    assert train(tmp_path, cfg)['perfect']['signature'] == metrics['signature']
    from wp_study.report import report
    page = report(tmp_path, cfg)
    assert metrics['selected_model'] in page.read_text()
    assert (tmp_path/'summary.png').stat().st_size > 1000


@pytest.mark.parametrize('family', ['cdl-b','cdl-c','cdl-d','uma','umi','rt'])
@pytest.mark.parametrize('scenario', ['1UE1L', '1UE2L', '2UE4L'])
def test_physical_channels_save_and_replay(tmp_path, family, scenario):
    from wp_study.physics import channel
    cfg = settings(channels=[family], scenarios=[scenario], drops_per_cell=1, num_prb=4, fft_size=64)
    row = plan(cfg)[0]
    sim, meta = channel(cfg, row, tmp_path)
    replay, same = channel(cfg, row, tmp_path, create=False)
    np.testing.assert_array_equal(sim.h_frozen.cpu().numpy(), replay.h_frozen.cpu().numpy())
    assert meta == same
    assert np.isfinite(list(meta['features'].values())).all()
    artifact = tmp_path/'channels'/row['channel_id']/'channel.npz'
    with artifact.open('ab') as f:
        f.write(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        channel(cfg, row, tmp_path, create=False)


@pytest.mark.parametrize('scenario', ['1UE1L','1UE2L','2UE4L'])
def test_multilayer_end_to_end_and_probe_resume(tmp_path, scenario):
    from wp_study.physics import channel, Probe
    cfg = settings(scenarios=[scenario], drops_per_cell=1, num_prb=4, fft_size=64, blocks_per_ue=4, batch_size=2)
    for row in plan(cfg):
        sim, meta = channel(cfg, row, tmp_path)
        path = tmp_path/'probes'/f'{row["id"]}.json'
        probe = Probe(sim, cfg, row, path, meta['sha256'])
        result = probe(40.)
        assert result['errors_per_ue'] == [0]*sim.cfg.num_ue
        assert result['blocks_per_ue'] == [4]*sim.cfg.num_ue
        assert Probe(sim, cfg, row, path, meta['sha256'])(40.) == result


def test_configuration_rejects_nonfinite_and_invalid_keys(tmp_path):
    path = tmp_path/'config.json'
    for value in ({'snr_max':float('inf')}, {'wrong_key':1}, {'scenarios':['2UE4L'], 'num_rx_ant':2}):
        path.write_text(json.dumps(value))
        with pytest.raises(ValueError):
            config(path)
    path.write_text(json.dumps({'rt':{'scene':'floor_wall'}}))
    assert config(path)['rt']['samples_per_src'] == DEFAULT['rt']['samples_per_src']


def test_real_rt_scene(tmp_path):
    from wp_study.physics import channel
    cfg = settings(channels=['rt'], drops_per_cell=1, num_prb=4, fft_size=64)
    cfg['rt']['scene'] = 'floor_wall'
    sim, meta = channel(cfg, plan(cfg)[0], tmp_path)
    assert meta['geometry']['scene'] == 'floor_wall'
    assert sim.h_frozen.abs().sum().item() > 0


def test_merge_real_artifacts_and_idempotence(tmp_path):
    from wp_study.physics import channel
    cfg = settings(drops_per_cell=1, num_prb=4, fft_size=64)
    source, target = tmp_path/'source', tmp_path/'target'
    source.mkdir(); target.mkdir()
    initialize(source, cfg); initialize(target, cfg)
    row = plan(cfg)[0]
    _, meta = channel(cfg, row, source)
    result = dict(row, channel_sha256=meta['sha256'], status='uncertain')
    write_json(source/'results'/f'{row["id"]}.json', result)
    merge(target, [source], cfg)
    merge(target, [source], cfg)
    assert (target/'channels'/row['channel_id']/'channel.npz').exists()
    result['status'] = 'above_range'
    write_json(source/'results'/f'{row["id"]}.json', result)
    with pytest.raises(ValueError, match='Conflicting result'):
        merge(target, [source], cfg)
