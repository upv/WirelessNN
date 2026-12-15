"""Capture/replay, user estimators, held-out pilots and real IQ adapter contracts."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from nr_ul_sim import NRUplinkSimulator, SimConfig
from nr_ul_sim.dmrs_capture import (Capture, capture_simulation, estimate_grid,
                                    evaluate_simulation, held_out_pilot_error)
from nr_ul_sim.dmrs_lab import PilotEstimator, to_numpy
from nr_ul_sim.iq_recording import load_iq, ofdm_demodulate


def simulator():
    return NRUplinkSimulator(SimConfig(num_prb=8, fft_size=128, num_ue=1,
                                      num_layers=1, num_ue_ant=1, num_rx_ant=1,
                                      num_interferers=0, receivers=('lmmse',),
                                      channel_estimators=('perfect',),
                                      num_cdm_groups_without_data=1))


def test_capture_save_replay_and_numpy_matches_torch(tmp_path):
    sim = simulator()
    cap = capture_simulation(sim, slots=2, snr_db=10.)
    a = cap.arrays
    assert a['received'].shape == (2,1,14,96)
    np.testing.assert_allclose(a['clean_received']+a['noise'], a['received'], atol=1e-6)
    np.testing.assert_allclose(a['transmitted'][:,None]*a['truth'], a['clean_received'], atol=1e-6)
    p = tmp_path / 'capture.npz'
    cap.save(p)
    with pytest.raises(FileExistsError):
        cap.save(p)
    restored = Capture.load(p)
    for k in a:
        np.testing.assert_array_equal(restored.arrays[k], a[k])
    estimates = {}
    y = torch.nn.functional.pad(torch.as_tensor(a['received'], device=sim.device)[:,None], sim.cfg.guard_carriers)
    for time in ('nearest','linear_hold','linear_extrapolate','average'):
        e = estimate_grid(a['received'], a['pilots'], time=time, noise_variance=.1)
        h, v = PilotEstimator(sim, 'linear_hold', time)(y, .1)
        np.testing.assert_allclose(e.h, to_numpy(h)[:,0,:,0,0], atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(e.variance, to_numpy(v).reshape(14,96), atol=1e-7)
        estimates[time] = e
    estimates['perfect'] = replace(e, h=a['truth'], variance=np.zeros_like(e.variance))
    result = evaluate_simulation(sim, cap, estimates)
    replay_sim = NRUplinkSimulator(SimConfig(**restored.metadata['config']))
    replay = evaluate_simulation(replay_sim, restored, estimates)
    assert result['metrics'] == replay['metrics']
    for name in estimates:
        np.testing.assert_array_equal(result['decoded'][name], replay['decoded'][name])
        assert result['llr'][name].shape[0] == 2
        assert result['crc'][name].size == 2
    assert result['metrics'][-1]['nmse_data'] == 0
    wrong = simulator()
    wrong.cfg.speed_kmh += 1
    with pytest.raises(ValueError, match='configuration differs'):
        evaluate_simulation(wrong, cap, estimates)


def test_heldout_symbol_is_not_used_for_training():
    pilots = np.zeros((14,24), complex)
    pilots[[2,7,11],::2] = 1j
    truth = 2+.02j*np.arange(14)[:,None]+.01*np.arange(24)[None,:]
    received = (truth*pilots)[None,None]
    score = held_out_pilot_error(received, pilots, 7)
    np.testing.assert_allclose(score, 0, atol=1e-25)
    perturbed = received.copy()
    perturbed[:,:,7,:] *= 2
    assert held_out_pilot_error(perturbed, pilots, 7).item() > .2
    single = pilots.copy(); single[[2,11]] = 0
    with pytest.raises(ValueError, match='no nonzero'):
        held_out_pilot_error(received, single, 7)


@pytest.mark.parametrize('bad', [-1., np.nan, np.inf])
def test_invalid_noise(bad):
    with pytest.raises(ValueError, match='noise_variance'):
        estimate_grid(np.ones((1,1,14,24),complex), np.ones((14,24),complex), noise_variance=bad)


def test_recording_cannot_claim_simulated_ber():
    with pytest.raises(ValueError, match='real recordings'):
        evaluate_simulation(None, Capture({}, {'source':'recording'}), {})


@pytest.mark.parametrize('format', ['npy','npz','cf32_le','ci16_le'])
def test_iq_import_channels_and_scale(tmp_path, format):
    iq = (np.arange(24).reshape(2,12)+1j*np.arange(24,48).reshape(2,12)).astype(np.complex64)
    path = tmp_path / ('input.'+format)
    if format == 'npy':
        np.save(path,iq)
    elif format == 'npz':
        np.savez(path,iq=iq)
    else:
        raw = np.stack([iq.T.real, iq.T.imag],axis=-1)
        raw.astype('<f4' if format=='cf32_le' else '<i2').tofile(path)
    got = load_iq(path, format=format, channels=2, scale=.5)
    np.testing.assert_array_equal(got,iq*.5)


def test_iq_rejects_pickle_and_truncated_frames(tmp_path):
    path = tmp_path / 'object.npz'
    np.savez(path, iq=np.array([{'not':'IQ'}],dtype=object))
    with pytest.raises(ValueError):
        load_iq(path,format='npz')
    path = tmp_path / 'partial.raw'
    path.write_bytes(b'123')
    with pytest.raises(ValueError,match='truncated'):
        load_iq(path,format='ci16_le')


def test_ofdm_roundtrip_variable_cp_cfo_timing_and_allocation():
    rng = np.random.default_rng(42)
    grid = rng.normal(size=(2,4,64))+1j*rng.normal(size=(2,4,64))
    symbols = np.fft.ifft(np.fft.ifftshift(grid,axes=-1),norm='ortho')
    cp = [6,4,5,0]
    chunks = [np.concatenate((symbols[:,i,-n:] if n else symbols[:,i,:0], symbols[:,i]),axis=-1)
              for i,n in enumerate(cp)]
    iq = np.pad(np.concatenate(chunks,axis=-1),((0,0),(17,0)))
    fs, cfo = 1.92e6, 750.
    iq *= np.exp(2j*np.pi*cfo*np.arange(iq.shape[-1])/fs)
    got = ofdm_demodulate(iq,fft_size=64,cp_lengths=cp,sample_rate_hz=fs,
                          start_sample=17,cfo_hz=cfo,bins=np.arange(8,56))
    np.testing.assert_allclose(got,grid[...,8:56],atol=2e-14)
    with pytest.raises(ValueError, match='full requested'):
        ofdm_demodulate(iq[:,:-1],fft_size=64,cp_lengths=cp,sample_rate_hz=fs,start_sample=17)
    with pytest.raises(ValueError, match='contiguous'):
        ofdm_demodulate(iq,fft_size=64,cp_lengths=cp,sample_rate_hz=fs,bins=[1,3])
