"""Import numeric baseband IQ and demodulate an explicitly aligned OFDM window.

This is an offline adapter, not an SDR driver or a blind NR synchronizer.

It sits in front of the receive chain for real recordings: complex baseband
samples from a file are turned into the frequency-domain resource grid
``[RX, T, F]`` that the DMRS laboratory (:mod:`nr_ul_sim.dmrs_capture`)
consumes, see ``notebooks/02_dmrs_iq_recording.ipynb``.

* :func:`load_iq` reads ``npy``/``npz`` complex arrays or raw interleaved
  ``cf32_le`` / ``ci16_le`` files into ``iq [RX, sample]``.
* :func:`ofdm_demodulate` removes the cyclic prefix of each symbol, corrects a
  known carrier frequency offset (CFO), applies a unitary FFT, centres DC and
  selects the allocated bins.

Everything the caller knows about the waveform (start of the first CP, the
per-symbol CP lengths of TS 38.211 5.3.1, the sample rate, the CFO and the
allocated bins) is passed explicitly. Nothing is estimated here: no timing
search, no CFO estimation, no TS 38.211 5.4 upconversion phase compensation.
"""
from pathlib import Path

import numpy as np


def load_iq(path, *, format="npy", key="iq", channels=1, scale=1.):
    """Return complex [RX, sample]. No layout detection or pickle deserialization.

    npy/npz: complex [sample] or [RX,sample]. cf32_le: sample-major
    interleaved channels, little-endian float32 I,Q. ci16_le: same layout with
    signed int16 I,Q; use scale=1/32768 when full-scale normalization is desired.
    """
    if not isinstance(channels, int) or channels < 1 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("positive integer channels and finite positive scale required")
    path = Path(path)
    if format in ("npy", "npz"):
        if format == "npy":
            iq = np.load(path, allow_pickle=False)
        else:
            with np.load(path, allow_pickle=False) as z:
                iq = z[key]
        if not isinstance(iq, np.ndarray) or not np.iscomplexobj(iq):
            raise ValueError("NPY/NPZ IQ must be a complex numeric array")
        if iq.ndim == 1:
            iq = iq[None]
        if iq.ndim != 2 or iq.shape[0] != channels:
            raise ValueError("expected [RX,sample] with the specified channel count")
    elif format in ("cf32_le", "ci16_le"):
        # Raw file layout: for each sample, for each channel, I then Q.
        # One frame is channels·2 values, so the file size must be a multiple
        # of it. reshape gives [sample, RX, I/Q]; the transpose gives [RX, sample].
        dtype = np.dtype("<f4" if format == "cf32_le" else "<i2")
        if path.stat().st_size % (dtype.itemsize * 2 * channels):
            raise ValueError("truncated interleaved IQ frame")
        raw = np.fromfile(path, dtype=dtype).reshape(-1, channels, 2).astype(np.float32)
        iq = (raw[..., 0] + 1j*raw[..., 1]).T
    else:
        raise ValueError("format must be npy, npz, cf32_le or ci16_le")
    if not iq.shape[-1] or not np.isfinite(iq).all():
        raise ValueError("IQ must be nonempty and finite")
    return iq * scale


def ofdm_demodulate(iq, *, fft_size, cp_lengths, sample_rate_hz, start_sample=0,
                    cfo_hz=0., bins=None):
    """CP removal, explicit CFO correction, unitary FFT and fftshift.

    start_sample is the first CP sample. cp_lengths specifies every symbol's CP
    in samples (including any longer NR CPs); no constant-CP assumption is made.
    bins indexes fftshift order: DC=fft_size//2. Supply actual allocated bins,
    not a guessed centred BWP. Returns [RX,symbol,selected_bin].

    For symbol l with CP length cp_l and N = fft_size, the useful part starts at
    n_l = start_sample + Σ_{j<l} (cp_j + N) + cp_l, i.e. the FFT window is
    placed right at the end of the CP (no back-off into the CP), and

        Y_l[k] = (1/√N) · Σ_{n=0}^{N-1} y[n_l + n] · exp(-j2π·cfo·(n_l + n)/fs) · exp(-j2π·k·n/N)

    followed by fftshift, so output index N/2 is DC (k = 0). The CFO phase uses
    the absolute sample index, which keeps the de-rotation continuous across
    symbols and CPs; a residual common phase per symbol is left to the channel
    estimate.

    Args:
        iq: complex [RX, sample].
        fft_size: N, samples of the useful symbol part.
        cp_lengths: int [T], CP length of every symbol in samples.
        sample_rate_hz: fs, must match N · subcarrier spacing for NR numerology.
        start_sample: index of the first CP sample of the first symbol (timing).
        cfo_hz: known CFO to remove (positive = received carrier above nominal).
        bins: contiguous increasing indices in fftshift order; default all N.

    Returns:
        complex [RX, T, len(bins)].
    """
    iq = np.asarray(iq)
    cp = np.asarray(cp_lengths)
    if iq.ndim != 2 or not np.iscomplexobj(iq) or not np.isfinite(iq).all():
        raise ValueError("finite complex IQ [RX,sample] required")
    if (not isinstance(fft_size, int) or fft_size < 1 or not isinstance(start_sample, int)
            or start_sample < 0 or cp.ndim != 1 or not len(cp)
            or cp.dtype.kind not in "iu" or np.any(cp < 0) or np.any(cp > fft_size)):
        raise ValueError("invalid FFT, start sample or per-symbol CP lengths")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0 or not np.isfinite(cfo_hz):
        raise ValueError("finite positive sample rate and finite CFO required")
    required = int(np.sum(cp, dtype=np.int64)) + fft_size*len(cp)
    if start_sample + required > iq.shape[-1]:
        raise ValueError("recording does not contain the full requested OFDM window")
    if bins is None:
        bins = np.arange(fft_size)
    bins = np.asarray(bins)
    if (bins.ndim != 1 or bins.dtype.kind not in "iu" or not len(bins)
            or np.any(bins < 0) or np.any(bins >= fft_size) or np.any(np.diff(bins) != 1)):
        raise ValueError("bins must be contiguous increasing fftshift indices")
    # Walk the symbols in time order. Per symbol: skip its CP, take N samples,
    # de-rotate by exp(-j2π·cfo·n/fs) on the absolute sample index n, unitary
    # FFT (norm="ortho": 1/√N, so energy per symbol is preserved), fftshift
    # to put DC at N/2, keep the allocated bins.
    # grid: [RX, N]; result entries: [RX, len(bins)]
    result, offset = [], start_sample
    for prefix in cp:
        begin = offset + int(prefix)
        samples = iq[:, begin:begin+fft_size]
        phase = np.exp(-2j*np.pi*cfo_hz*np.arange(begin, begin+fft_size)/sample_rate_hz)
        grid = np.fft.fftshift(np.fft.fft(samples*phase, axis=-1, norm="ortho"), axes=-1)
        result.append(grid[:, bins])
        offset = begin+fft_size
    return np.stack(result, axis=1)
