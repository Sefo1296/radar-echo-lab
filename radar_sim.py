"""Deterministic, educational pulsed-chirp radar simulator.

Complex baseband, matched filtering and a two-pulse delay-line canceller.
Only stationary clutter, one moving point target and AWGN are modeled.
No antenna pattern, multipath, detection probability, CFAR, or propagation loss.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.signal import fftconvolve

C = 299_792_458.0
FC = 10e9   # 10 GHz illustrative carrier
FS = 20e6  # 20 MS/s complex baseband
BW = 10e6  # chirp occupied bandwidth
TP = 8e-6  # 8 microsecond chirp
PRF = 4000.0 # 4 kHz repetition
NP = 48
NF = 800
LAMBDA = C / FC
RANGE_BIN_M = C / (2.0 * FS)
RESOLUTION_M = C / (2.0 * BW)
BLIND_SPEED_M_S = LAMBDA * PRF / 2.0
UNAMBIGUOUS_SPEED_M_S = LAMBDA * PRF / 4.0


@dataclass
class RadarResult:
    speed: float
    target_range: float
    clutter_pct: int
    range_m: np.ndarray
    raw: np.ndarray
    compressed: np.ndarray
    mti: np.ndarray
    pure_clutter: np.ndarray
    filtered_clutter: np.ndarray
    tx: np.ndarray
    fast_time_us: np.ndarray
    db_raw_range: np.ndarray
    db_pc_range: np.ndarray
    db_mti_range: np.ndarray
    range_doppler_db: np.ndarray
    mti_doppler_db: np.ndarray
    doppler_speed: np.ndarray
    mti_gain: float
    suppression_db: float
    iq_t_ms: np.ndarray
    iq_i: np.ndarray
    iq_q: np.ndarray
    clutter_ranges: np.ndarray


def db20(x, floor=1e-10):
    return 20 * np.log10(np.maximum(np.abs(x), floor))


@lru_cache(maxsize=2)
def _base_scene():
    rng = np.random.default_rng(2026)
    chirp_t = np.arange(round(TP * FS)) / FS
    k = BW / TP
    tx = np.exp(1j * np.pi * k * (chirp_t - TP / 2)**2)
    clutter_ranges = rng.uniform(440, 5250, 105)
    clutter_amp = rng.uniform(.32, 1.22, len(clutter_ranges)) * np.exp(1j*rng.uniform(-np.pi,np.pi,len(clutter_ranges)))
    clutter_amp[0] = 2.0 * np.exp(1j*.9)
    clutter_amp[1] = 1.8 * np.exp(-1j*1.2)
    noise = rng.standard_normal((NP, NF)) + 1j*rng.standard_normal((NP, NF))
    clutter_jitter = (rng.standard_normal((NP, len(clutter_ranges))) + 1j*rng.standard_normal((NP, len(clutter_ranges))))*.018
    return tx, clutter_ranges, clutter_amp, noise, clutter_jitter


def _matfilt(x,tx):
    return fftconvolve(x, np.conj(tx[::-1])[None,:], mode='full', axes=1)[:,len(tx)-1:len(tx)-1+NF]


def simulate(clutter_pct=78, speed=18.0, target_range=2600.0) -> RadarResult:
    """Create all plots from the *same* synthetic radar returns.
    Clutter percentage scales stationary-scatterer amplitudes; it is not a probability.
    """
    clutter_pct = int(np.clip(clutter_pct, 0, 100))
    speed = float(np.clip(speed, 0, 75))
    target_range = float(np.clip(target_range, 950, 4500))
    tx, clutter_ranges, scatter_amp, noise, jitter = _base_scene()
    clutter = np.zeros((NP,NF),np.complex128)
    scale = .04 + clutter_pct / 100 * 1.18
    for j, r in enumerate(clutter_ranges):
        start = int(round(2 * r * FS / C))
        if start + len(tx) >= NF: continue
        clutter[:,start:start+len(tx)] += scale * scatter_amp[j] * (1 + jitter[:,j,None]) * tx[None,:]
    target = np.zeros_like(clutter)
    start = int(round(2 * target_range * FS / C))
    slow_phase = np.exp(1j * 4 * np.pi * speed * np.arange(NP) / (LAMBDA * PRF))
    target[:,start:start+len(tx)] = .67 * slow_phase[:,None] * tx[None,:]
    receiver_noise = .23 * noise
    raw = clutter + target + receiver_noise
    pc = _matfilt(raw, tx)
    pc_clutter = _matfilt(clutter,tx)
    mti = pc[1:] - pc[:-1]
    mti_clutter = pc_clutter[1:] - pc_clutter[:-1]
    rng_m = np.arange(NF) * RANGE_BIN_M
    # Plot as relative dB against the largest unfiltered range-profile bin.
    raw_mag = np.sqrt(np.mean(np.abs(raw)**2,axis=0))
    pc_mag = np.sqrt(np.mean(np.abs(pc)**2,axis=0))
    mti_mag = np.sqrt(np.mean(np.abs(mti)**2,axis=0))
    ref = max(float(pc_mag.max()),1e-12)
    # Uncompressed raw plots are shown in relative intensity scaled to each method's peak.
    db_raw = db20(raw_mag / max(raw_mag.max(),1e-12))
    db_pc = db20(pc_mag/ref)
    db_mti = db20(mti_mag/ref)
    # Power reduction in clutter-only data, same matched-filter output, measured model-wide.
    before = np.mean(np.abs(pc_clutter)**2)
    after = np.mean(np.abs(mti_clutter)**2)
    suppression = 10 * np.log10(max(before,1e-20) / max(after,1e-20))
    # Doppler FFT of matched-filtered data with the same dB reference for fair comparison.
    weights = np.hanning(NP)
    rd = np.fft.fftshift(np.fft.fft(pc * weights[:,None],axis=0),axes=0)
    mti_for_fft = np.concatenate([np.zeros((1,NF),complex),mti],axis=0)
    rd_mti = np.fft.fftshift(np.fft.fft(mti_for_fft * weights[:,None],axis=0),axes=0)
    rd_ref = max(float(np.abs(rd).max()),1e-12)
    v = np.fft.fftshift(np.fft.fftfreq(NP, d=1/PRF)) * LAMBDA / 2
    iq_t = np.linspace(0, 2.3, 260) * 1e-3
    # I/Q at a virtual 1 kHz display IF; slow time Doppler controls its motion direction.
    display_f = (speed * 2 / LAMBDA)
    z = np.exp(1j*2*np.pi*display_f*iq_t)
    gain = abs(1 - np.exp(-1j*4*np.pi*speed/(LAMBDA*PRF)))
    return RadarResult(speed,target_range,clutter_pct,rng_m,raw,pc,mti,pc_clutter,mti_clutter,
                       tx,np.arange(NF)/FS*1e6,db_raw,db_pc,db_mti,
                       db20(np.abs(rd)/rd_ref),db20(np.abs(rd_mti)/rd_ref),v,gain,
                       suppression,iq_t*1e3,z.real,z.imag,clutter_ranges)


if __name__ == '__main__':
    for speed in [0, 18, 30, BLIND_SPEED_M_S, 75]:
        r=simulate(78,speed,2600)
        print(f'speed={speed:.2f} m/s  MTI amplitude response={r.mti_gain:.5f}  stationary-clutter reduction={r.suppression_db:.1f} dB')
        assert r.compressed.shape == (NP,NF)
        assert r.mti.shape == (NP-1,NF)
    assert simulate(speed=0).mti_gain < 1e-10
    assert simulate(speed=BLIND_SPEED_M_S).mti_gain < 1e-9
