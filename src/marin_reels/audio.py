"""Audio cleanup: wind reduction, loudness normalisation, wind-noise measurement.

All ffmpeg filter strings are built by pure functions; the only functions that run
processes are `measure_loudness` (loudnorm pass 1) and `measure_wind_noise`.
"""

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt


class AudioError(RuntimeError):
    """An ffmpeg audio analysis step failed."""


@dataclass(frozen=True)
class AudioConfig:
    """Tunables for audio cleanup. Defaults are starting points to tune on real footage."""

    # Wind reduction (default strength).
    highpass_hz: float = 120.0
    denoise_nr_db: float = 12.0  # afftdn noise reduction amount (dB)
    denoise_floor_db: float = -40.0  # afftdn noise floor (dB)
    # Stronger settings used when the clip is a descent (wind is worst there).
    descent_highpass_hz: float = 150.0
    descent_nr_db: float = 20.0
    # Loudness targets (Instagram-friendly).
    target_lufs: float = -14.0
    true_peak_db: float = -1.5
    loudness_range: float = 11.0
    sample_rate: int = 48000
    # Wind-noise heuristic: share of energy below `wind_cutoff_hz`.
    wind_cutoff_hz: float = 200.0
    wind_analysis_rate: int = 16000
    # Clips with a ratio above this are considered too noisy to keep.
    wind_noise_max_ratio: float = 0.85


@dataclass(frozen=True)
class AudioProfile:
    """How to treat a clip's audio. `natural` keeps the original sound, only levelled."""

    name: str = "natural"
    reduce_wind: bool = False
    descent: bool = False  # use the stronger wind settings


@dataclass(frozen=True)
class LoudnessMeasurement:
    """Pass-1 `loudnorm` results, fed back into pass 2 for accurate normalisation."""

    input_i: float
    input_tp: float
    input_lra: float
    input_thresh: float
    target_offset: float


def wind_reduction_filters(profile: AudioProfile, config: AudioConfig) -> list[str]:
    """highpass + afftdn when `profile.reduce_wind`, stronger on descents; else empty."""
    if not profile.reduce_wind:
        return []
    if profile.descent:
        hp, nr = config.descent_highpass_hz, config.descent_nr_db
    else:
        hp, nr = config.highpass_hz, config.denoise_nr_db
    return [
        f"highpass=f={hp:g}",
        f"afftdn=nr={nr:g}:nf={config.denoise_floor_db:g}:tn=1",
    ]


def loudnorm_filter(config: AudioConfig, measured: LoudnessMeasurement | None = None) -> str:
    """`loudnorm` to the target LUFS.

    With `measured` this is the accurate two-pass form (linear gain); without it, the
    single-pass dynamic mode, which is good enough for pass 1 itself and as a fallback.
    """
    base = (
        f"loudnorm=I={config.target_lufs:g}:TP={config.true_peak_db:g}"
        f":LRA={config.loudness_range:g}"
    )
    if measured is None:
        return base
    return (
        f"{base}:measured_I={measured.input_i:g}:measured_TP={measured.input_tp:g}"
        f":measured_LRA={measured.input_lra:g}:measured_thresh={measured.input_thresh:g}"
        f":offset={measured.target_offset:g}:linear=true"
    )


def build_audio_filter(
    profile: AudioProfile,
    config: AudioConfig | None = None,
    measured: LoudnessMeasurement | None = None,
) -> str:
    """Full `-af` chain: wind reduction, loudnorm, resample to the output rate."""
    cfg = config or AudioConfig()
    parts = [
        *wind_reduction_filters(profile, cfg),
        loudnorm_filter(cfg, measured),
        # loudnorm upsamples internally to 192 kHz; bring it back down.
        f"aresample={cfg.sample_rate}",
    ]
    return ",".join(parts)


_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def parse_loudnorm_json(stderr: str) -> LoudnessMeasurement:
    """Pull the loudnorm summary JSON out of ffmpeg's stderr."""
    m = _JSON_RE.search(stderr)
    if m is None:
        raise AudioError(f"no loudnorm summary in ffmpeg output: ...{stderr[-500:]}")
    d = json.loads(m.group(0))
    return LoudnessMeasurement(
        input_i=float(d["input_i"]),
        input_tp=float(d["input_tp"]),
        input_lra=float(d["input_lra"]),
        input_thresh=float(d["input_thresh"]),
        target_offset=float(d["target_offset"]),
    )


def measure_loudness(
    path: Path,
    start_s: float,
    end_s: float,
    profile: AudioProfile,
    config: AudioConfig | None = None,
) -> LoudnessMeasurement:
    """Loudnorm pass 1 over [start_s, end_s], after the same wind filters pass 2 will use."""
    cfg = config or AudioConfig()
    chain = [*wind_reduction_filters(profile, cfg), loudnorm_filter(cfg) + ":print_format=json"]
    cmd = [
        "ffmpeg", "-hide_banner", "-nostdin", "-ss", f"{start_s:.3f}",
        "-t", f"{end_s - start_s:.3f}", "-i", str(path), "-vn",
        "-af", ",".join(chain), "-f", "null", "-",
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AudioError(f"loudnorm pass 1 failed: ...{proc.stderr[-1000:]}")
    return parse_loudnorm_json(proc.stderr)


def low_freq_energy_ratio(
    samples: npt.NDArray[np.floating] | npt.NDArray[np.integer],
    sample_rate: int,
    cutoff_hz: float,
) -> float:
    """Fraction of (DC-removed) spectral energy below `cutoff_hz`; 0.0 for silence."""
    if samples.size == 0:
        return 0.0
    x = samples.astype(np.float64)
    x = x - x.mean()
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    total = float(spec.sum())
    if total <= 0.0:
        return 0.0
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
    return float(spec[freqs < cutoff_hz].sum() / total)


def measure_wind_noise(
    path: Path, start_s: float, end_s: float, config: AudioConfig | None = None
) -> float:
    """Wind-noise heuristic in [0, 1]: share of energy below `wind_cutoff_hz`.

    Wind is low-frequency-heavy rumble, so a high ratio suggests the clip's audio is
    mostly wind. Compare against `AudioConfig.wind_noise_max_ratio` (see `is_too_windy`).
    Returns 0.0 for media without audio.
    """
    cfg = config or AudioConfig()
    if shutil.which("ffmpeg") is None:
        raise AudioError("ffmpeg not found on PATH")
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-ss", f"{start_s:.3f}",
        "-t", f"{end_s - start_s:.3f}", "-i", str(path), "-vn", "-ac", "1",
        "-ar", str(cfg.wind_analysis_rate), "-f", "s16le", "-",
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise AudioError(f"wind analysis failed: ...{proc.stderr.decode(errors='replace')[-500:]}")
    pcm = np.frombuffer(proc.stdout, dtype=np.int16)
    return low_freq_energy_ratio(pcm, cfg.wind_analysis_rate, cfg.wind_cutoff_hz)


def is_too_windy(ratio: float, config: AudioConfig | None = None) -> bool:
    return ratio > (config or AudioConfig()).wind_noise_max_ratio
