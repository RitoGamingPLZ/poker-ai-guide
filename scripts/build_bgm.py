"""Extract the God of Gamblers II suspense cue (pVjVcFvMSwI, t=3750s) and build audio/bgm.mp3.

Uses the cached source audio and BS-RoFormer checkpoint under DATA_ROOT (see scripts/poker_paths.py).
Intermediates stay under DATA_ROOT / "bgm-build" so the repository stays clean.
Requires PyAV (av), soundfile, scipy, librosa, and audio_separator (no ffmpeg binary required).
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
from pathlib import Path

import av
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter, uniform_filter1d
from scipy.signal import butter, istft, sosfiltfilt, stft

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from poker_paths import DATA_ROOT  # noqa: E402

RAW_AUDIO = DATA_ROOT / "voice-capture" / "raw" / "full_audio.webm"
SEP_MODEL_DIR = DATA_ROOT / "voice-training" / "sep_models"
SEP_MODEL_FILE = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
BUILD_DIR = DATA_ROOT / "bgm-build"
OUT_MP3 = ROOT_DIR / "audio" / "bgm.mp3"

SR = 48000
RAW_START_S = 3744.0
RAW_END_S = 3782.0
LOOP_PAD_S = 0.25
TARGET_RMS_DB = -24.44
SOFT_KNEE_DB = -5.0
PEAK_CEIL_DB = -3.0
MP3_BITRATE = 128000


def apply_rocm_shims() -> None:
    """Apply Windows ROCm 7.2.1 + PyTorch 2.9 compatibility shims before loading BS-RoFormer."""
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    import torch
    import torchaudio

    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False

    def _sf_load(filepath, *args, **kwargs):
        data, sr = sf.read(str(filepath), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr

    def _sf_save(filepath, src, sample_rate, **kwargs):
        arr = src.detach().cpu().numpy()
        if arr.ndim == 2:
            arr = arr.T
        sf.write(str(filepath), arr, sample_rate)

    torchaudio.load = _sf_load
    torchaudio.save = _sf_save


def fast_exit(code: int = 0) -> None:
    """Avoid Windows ROCm 7.2.1 DLL teardown deadlocks after GPU inference."""
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateProcess.restype = wintypes.BOOL
        k32.TerminateProcess(k32.GetCurrentProcess(), int(code))
    os._exit(int(code))


def decode_window(src_path: Path, start_s: float, end_s: float, out_wav: Path) -> Path:
    """Decode [start_s, end_s] from src_path via PyAV into a stereo float32 WAV."""
    if not src_path.exists():
        raise FileNotFoundError(f"Source audio not found: {src_path}")

    chunks = []
    sr = SR
    with av.open(str(src_path)) as ac:
        ac.seek(int(max(0.0, start_s - 2.0) * 1e6))
        for frame in ac.decode(audio=0):
            t0 = frame.time
            if t0 is None:
                continue
            arr = frame.to_ndarray()
            nb_ch = frame.layout.nb_channels
            if arr.ndim == 2 and arr.shape[0] != nb_ch:
                arr = arr.reshape(-1, nb_ch).T
            elif arr.ndim == 1:
                arr = arr[np.newaxis, :]
            arr = arr.astype(np.float32)
            sr = frame.sample_rate
            n = arr.shape[1]
            t1 = t0 + n / sr
            if t1 < start_s:
                continue
            if t0 > end_s:
                break
            i0 = max(0, int(round((start_s - t0) * sr)))
            i1 = min(n, int(round((end_s - t0) * sr)))
            if i1 > i0:
                chunks.append(arr[:, i0:i1])

    if not chunks:
        raise RuntimeError(f"No audio decoded in [{start_s}, {end_s}] from {src_path}")

    audio = np.concatenate(chunks, axis=1).T  # (samples, channels)
    sf.write(str(out_wav), audio, sr, subtype="FLOAT")
    print(f"[extract] Wrote {out_wav} ({audio.shape[0] / sr:.3f}s, {audio.shape[1]}ch, {sr} Hz)")
    return out_wav


def find_cached_instrumental(build_dir: Path) -> Path | None:
    candidates = sorted(build_dir.glob("*Instrumental*.wav"))
    return candidates[0] if candidates else None


def separate_instrumental(raw_wav: Path, force: bool) -> tuple[Path, bool]:
    """Run BS-RoFormer vocal removal; returns (instrumental_wav, used_gpu)."""
    cached = find_cached_instrumental(BUILD_DIR)
    if cached and not force:
        print(f"[separate] Reusing cached instrumental stem: {cached}")
        return cached, False

    model_path = SEP_MODEL_DIR / SEP_MODEL_FILE
    if not model_path.exists():
        raise FileNotFoundError(f"BS-RoFormer checkpoint not found: {model_path}")

    apply_rocm_shims()
    from audio_separator.separator import Separator

    # use_soundfile=True + WAV output + no chunking never invokes ffmpeg; bypass the startup probe.
    Separator.check_ffmpeg_installed = lambda self: None

    sep = Separator(
        model_file_dir=str(SEP_MODEL_DIR),
        output_dir=str(BUILD_DIR),
        output_format="WAV",
        output_single_stem="Instrumental",
        sample_rate=SR,
        use_soundfile=True,
        normalization_threshold=0.9,
    )
    print(f"[separate] Loading {SEP_MODEL_FILE}...")
    sep.load_model(SEP_MODEL_FILE)
    print(f"[separate] Separating {raw_wav}...")
    outputs = sep.separate(str(raw_wav))
    if not outputs:
        raise RuntimeError("audio-separator produced no output files")
    out_path = Path(outputs[0])
    if not out_path.is_absolute():
        out_path = BUILD_DIR / out_path
    if not out_path.exists():
        found = find_cached_instrumental(BUILD_DIR)
        if not found:
            raise FileNotFoundError(f"Expected separated output not found: {out_path}")
        out_path = found
    print(f"[separate] Saved instrumental stem: {out_path}")
    return out_path, True


def write_mp3(audio: np.ndarray, sr: int, out_path: Path, bitrate: int = MP3_BITRATE) -> None:
    """Encode mono float32 array to MP3 via PyAV libmp3lame."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mono = np.ascontiguousarray(audio.astype(np.float32).reshape(1, -1))
    with av.open(str(out_path), "w") as container:
        stream = container.add_stream("libmp3lame", rate=sr)
        stream.cctx.bit_rate = bitrate
        stream.cctx.layout = "mono"
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=sr)
        step = sr
        for i in range(0, mono.shape[1], step):
            chunk = np.ascontiguousarray(mono[:, i : i + step])
            frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="mono")
            frame.sample_rate = sr
            for rf in resampler.resample(frame):
                for pkt in stream.encode(rf):
                    container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)


def decode_mp3_mono(mp3_path: Path) -> tuple[np.ndarray, int]:
    chunks = []
    sr = SR
    with av.open(str(mp3_path)) as ac:
        for frame in ac.decode(audio=0):
            arr = frame.to_ndarray()
            if arr.ndim == 2:
                arr = arr.mean(axis=0)
            chunks.append(arr.astype(np.float32))
            sr = frame.sample_rate
    return np.concatenate(chunks), sr


def soft_limit(audio: np.ndarray, knee_db: float = SOFT_KNEE_DB, ceil_db: float = PEAK_CEIL_DB) -> np.ndarray:
    """Smooth tanh knee limiting above knee_db into ceil_db with zero hard clipping."""
    knee = 10.0 ** (knee_db / 20.0)
    ceil = 10.0 ** (ceil_db / 20.0)
    head = ceil - knee
    mag = np.abs(audio)
    out = audio.copy()
    mask = mag > knee
    if np.any(mask):
        over = (mag[mask] - knee) / head
        out[mask] = np.sign(audio[mask]) * (knee + head * np.tanh(over))
    return out


def db(val: float) -> float:
    return 20.0 * np.log10(max(val, 1e-12))


def suppress_clicks_hpss(mono: np.ndarray, sr: int, abs_start: float, abs_end: float, margin: float = 2.0) -> np.ndarray:
    """Replace [abs_start, abs_end] (with 100ms Hann crossfades) by its HPSS harmonic stem."""
    import librosa

    i0 = max(0, int(round((abs_start - RAW_START_S) * sr)))
    i1 = min(len(mono), int(round((abs_end - RAW_START_S) * sr)))
    pad = int(round(0.5 * sr))
    w0 = max(0, i0 - pad)
    w1 = min(len(mono), i1 + pad)
    harm, _ = librosa.effects.hpss(mono[w0:w1], margin=margin)
    out = mono.copy()
    xf = min(int(round(0.10 * sr)), (i1 - i0) // 2)
    mask = np.ones(i1 - i0, dtype=np.float32)
    if xf > 0:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32))
        mask[:xf] = ramp
        mask[-xf:] = ramp[::-1]
    h_seg = harm[i0 - w0 : i1 - w0]
    out[i0:i1] = mono[i0:i1] * (1.0 - mask) + h_seg * mask
    print(f"[hpss] Applied harmonic click suppression on {abs_start:.2f}s–{abs_end:.2f}s (margin={margin})")
    return out


def restore_audio(
    mono: np.ndarray,
    sr: int,
    start_s: float,
    end_s: float,
    wiener_alpha: float = 1.8,
    wiener_floor: float = 0.14,
    lpf_hz: float = 4500.0,
    high_cut_db: float = -4.0,
    deharsh_thresh_rel_db: float = -24.0,
    deharsh_ratio: float = 4.0,
) -> np.ndarray:
    """4-stage DSP restoration for the 1990 optical soundtrack instrumental stem."""
    import librosa

    # 1. Sub-rumble high-pass (35 Hz) + gentle optical-hiss low-pass (4.5 kHz).
    sos_hp = butter(4, 35.0, btype="highpass", fs=sr, output="sos")
    sos_lp = butter(2, lpf_hz, btype="lowpass", fs=sr, output="sos")
    y = sosfiltfilt(sos_lp, sosfiltfilt(sos_hp, mono)).astype(np.float32)

    # 2. Smooth STFT Wiener noise-floor suppression across the full 38s stem.
    _, _, spec = stft(y, fs=sr, window="hann", nperseg=2048, noverlap=1536, boundary="zeros")
    mag2 = (np.abs(spec) ** 2).astype(np.float32)
    noise2 = np.percentile(mag2, 12, axis=1, keepdims=True)
    gain_tf = np.clip((mag2 - wiener_alpha * noise2) / (mag2 + 1e-12), wiener_floor, 1.0)
    gain_tf = gaussian_filter(gain_tf, sigma=(1.5, 2.5)).astype(np.float32)
    _, y_rec = istft(spec * gain_tf, fs=sr, window="hann", nperseg=2048, noverlap=1536)
    y = y_rec[: len(y)].astype(np.float32)

    # 3. Harmonic-focused HPSS across active cue (+2s padding) to strip static/clicks.
    w0 = max(0, int(round((start_s - 2.0 - RAW_START_S) * sr)))
    w1 = min(len(y), int(round((end_s + 2.0 - RAW_START_S) * sr)))
    harm, _ = librosa.effects.hpss(y[w0:w1], margin=(1.0, 2.5))
    resid = y[w0:w1] - harm
    sos_res_lp = butter(2, 900.0, btype="lowpass", fs=sr, output="sos")
    low_resid = sosfiltfilt(sos_res_lp, resid).astype(np.float32)
    cleaned = y.copy()
    cleaned[w0:w1] = harm.astype(np.float32) + 0.20 * low_resid

    # 4. Dynamic 1.8-4.5 kHz de-harshing + warm presence shelf.
    active = cleaned[int(round((start_s - RAW_START_S) * sr)) : int(round((end_s - RAW_START_S) * sr))]
    full_rms_db = db(float(np.sqrt(np.mean(active**2))))
    sos_xover = butter(2, 1800.0, btype="lowpass", fs=sr, output="sos")
    low = sosfiltfilt(sos_xover, cleaned).astype(np.float32)
    high = cleaned - low
    env_win = max(1, int(round(0.150 * sr)))
    high_rms = np.sqrt(np.maximum(uniform_filter1d(high**2, size=env_win, mode="nearest"), 1e-12))
    env_db = 20.0 * np.log10(high_rms)
    thresh_db = full_rms_db + deharsh_thresh_rel_db
    over_db = np.maximum(env_db - thresh_db, 0.0)
    dyn_cut_db = -over_db * (1.0 - 1.0 / deharsh_ratio)
    total_gain = (10.0 ** ((high_cut_db + dyn_cut_db) / 20.0)).astype(np.float32)
    out = low + high * total_gain

    print(
        f"[restore] HP=35Hz LP={lpf_hz:.0f}Hz | Wiener a={wiener_alpha} floor={wiener_floor} | "
        f"HPSS margin=(1.0,2.5) + 0.20*resid<900Hz | high_cut={high_cut_db:+.1f}dB "
        f"deharsh>{thresh_db:.1f}dB ({deharsh_ratio}:1, min_dyn={float(dyn_cut_db.min()):.1f}dB)"
    )
    return out


def print_band_report(label: str, audio: np.ndarray, sr: int) -> None:
    spec = np.abs(np.fft.rfft(audio * np.hanning(len(audio)))) ** 2
    freqs = np.fft.rfftfreq(len(audio), 1 / sr)
    tot = float(spec.sum()) + 1e-12
    bands = [(0, 600, "<600Hz"), (600, 2000, "600-2k"), (2000, 4500, "2k-4.5k"), (4500, sr // 2, ">4.5k")]
    parts = [f"{name}={100.0 * float(spec[(freqs >= lo) & (freqs < hi)].sum()) / tot:5.2f}%" for lo, hi, name in bands]
    print(f"[bands] {label:16s} | " + " | ".join(parts))


def build_loop(
    mono: np.ndarray,
    sr: int,
    start_s: float,
    duration_s: float,
    xfade_s: float,
    hpss_windows: list[tuple[float, float]],
    hpss_margin: float,
    wiener_alpha: float = 1.8,
    wiener_floor: float = 0.14,
    lpf_hz: float = 4500.0,
    high_cut_db: float = -4.0,
    deharsh_thresh_rel_db: float = -24.0,
    deharsh_ratio: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    clean = restore_audio(
        mono,
        sr,
        start_s=start_s,
        end_s=start_s + duration_s + xfade_s,
        wiener_alpha=wiener_alpha,
        wiener_floor=wiener_floor,
        lpf_hz=lpf_hz,
        high_cut_db=high_cut_db,
        deharsh_thresh_rel_db=deharsh_thresh_rel_db,
        deharsh_ratio=deharsh_ratio,
    )

    for hs, he in hpss_windows:
        clean = suppress_clicks_hpss(clean, sr, hs, he, margin=hpss_margin)

    i_start = int(round((start_s - RAW_START_S) * sr))
    n = int(round(duration_s * sr))
    x = int(round(xfade_s * sr))
    if i_start < 0 or i_start + n + x > len(clean):
        raise ValueError(
            f"Loop window [{start_s}, {start_s + duration_s + xfade_s}] exceeds buffer "
            f"[{RAW_START_S}, {RAW_START_S + len(clean) / sr:.3f}]"
        )

    seg = clean[i_start : i_start + n + x]
    t = np.linspace(0.0, 1.0, x, endpoint=True, dtype=np.float32)
    w_in = np.sin(0.5 * np.pi * t)
    w_out = np.cos(0.5 * np.pi * t)

    loop = seg[:n].copy()
    loop[:x] = seg[:x] * w_in + seg[n : n + x] * w_out

    # RMS normalization followed by smooth soft peak limiting.
    rms = float(np.sqrt(np.mean(loop**2)))
    gain = (10.0 ** (TARGET_RMS_DB / 20.0)) / max(rms, 1e-9)
    loop = soft_limit(loop * gain, knee_db=SOFT_KNEE_DB, ceil_db=PEAK_CEIL_DB)

    print_band_report("loop full", loop, sr)
    s7 = int(round((3757.0 - start_s) * sr))
    s10 = int(round((3760.0 - start_s) * sr))
    if 0 <= s7 < s10 <= len(loop):
        print_band_report("3757-3760s", loop[s7:s10], sr)

    # Periodic guard padding so Web Audio looping over [LOOP_PAD_S, LOOP_PAD_S + duration_s]
    # stays sample-accurate across browsers with differing MP3 encoder-delay handling.
    p = int(round(LOOP_PAD_S * sr))
    padded = np.concatenate([loop[-p:], loop, loop[:p]])
    return loop, padded


def verify_mp3_seam(mp3_path: Path, duration_s: float) -> None:
    decoded, sr = decode_mp3_mono(mp3_path)
    dec_dur = len(decoded) / sr
    min_dur = duration_s + 2.0 * LOOP_PAD_S
    print(f"[verify] Decoded {mp3_path.name}: {dec_dur:.4f}s @ {sr} Hz (need >= {min_dur:.4f}s)")
    if dec_dur < min_dur - 0.01:
        raise RuntimeError(f"Decoded MP3 shorter than expected: {dec_dur:.4f}s < {min_dur:.4f}s")

    for offset_s in (0.0, 0.024):
        i_a = int(round((LOOP_PAD_S + offset_s) * sr))
        i_b = int(round((LOOP_PAD_S + offset_s + duration_s) * sr))
        if i_b >= len(decoded):
            continue
        jump = abs(float(decoded[i_b] - decoded[i_a]))
        # Compare boundary sample step to local RMS near the seam.
        win = decoded[max(0, i_a - 480) : min(len(decoded), i_a + 480)]
        local_rms = float(np.sqrt(np.mean(win**2)))
        ratio = jump / max(local_rms, 1e-6)
        # Also compute 20ms step jump across wrapped boundary: decoded[i_b-1] -> decoded[i_a]
        step = abs(float(decoded[i_a] - decoded[i_b - 1]))
        print(
            f"[verify] offset={offset_s:+.3f}s | wrap diff={jump:.5f} ({ratio:.3f}x rms) | "
            f"adj step={step:.5f} | local rms={local_rms:.5f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-run BS-RoFormer separation")
    parser.add_argument("--inspect-only", action="store_true", help="Only extract, separate, and write inspection MP3")
    parser.add_argument("--start", type=float, default=3750.0, help="Loop start timestamp (seconds)")
    parser.add_argument("--duration", type=float, default=19.8, help="Loop period duration (seconds)")
    parser.add_argument("--xfade", type=float, default=2.2, help="Equal-power overlap-add crossfade (seconds)")
    parser.add_argument(
        "--hpss",
        action="append",
        default=[],
        metavar="START:END",
        help="Apply HPSS harmonic replacement on absolute window (repeatable, e.g. 3768.0:3769.9)",
    )
    parser.add_argument("--hpss-margin", type=float, default=2.0, help="HPSS separation margin")
    parser.add_argument("--wiener-alpha", type=float, default=1.8, help="Wiener over-subtraction factor")
    parser.add_argument("--wiener-floor", type=float, default=0.14, help="Minimum Wiener gain floor")
    parser.add_argument("--lpf-hz", type=float, default=4500.0, help="Optical-hiss low-pass cutoff (Hz)")
    parser.add_argument("--high-cut-db", type=float, default=-4.0, help="Static >1.8kHz attenuation (dB)")
    parser.add_argument(
        "--deharsh-thresh", type=float, default=-24.0, help="Dynamic >1.8kHz threshold relative to RMS (dB)"
    )
    parser.add_argument("--deharsh-ratio", type=float, default=4.0, help="Dynamic >1.8kHz compression ratio")
    args = parser.parse_args()

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    raw_wav = BUILD_DIR / f"raw_{int(RAW_START_S)}_{int(RAW_END_S)}.wav"
    if args.force or not raw_wav.exists():
        decode_window(RAW_AUDIO, RAW_START_S, RAW_END_S, raw_wav)
    else:
        print(f"[extract] Reusing cached raw window: {raw_wav}")

    inst_wav, used_gpu = separate_instrumental(raw_wav, force=args.force)

    exit_code = 1
    try:
        data, sr = sf.read(str(inst_wav), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sr != SR:
            import librosa

            mono = librosa.resample(mono, orig_sr=sr, target_sr=SR)
            sr = SR
        print(f"[inst] Loaded {inst_wav.name}: {len(mono) / sr:.3f}s @ {sr} Hz")

        # Write inspection MP3 covering 3749.0..3778.0s.
        ins0 = int(round((3749.0 - RAW_START_S) * sr))
        ins1 = int(round((3778.0 - RAW_START_S) * sr))
        ins_mp3 = BUILD_DIR / "inst_3749_3778.mp3"
        write_mp3(mono[ins0:ins1], sr, ins_mp3, bitrate=128000)
        print(f"[inspect] Wrote {ins_mp3} ({ins_mp3.stat().st_size} bytes)")

        if args.inspect_only:
            # Print 0.25s RMS profile for 3749.0..3777.5s
            hop = int(0.25 * sr)
            for idx in range(ins0, min(len(mono) - hop, ins1), hop):
                t_abs = RAW_START_S + idx / sr
                seg = mono[idx : idx + hop]
                rms = float(np.sqrt(np.mean(seg**2)))
                print(f"  {t_abs:7.2f}s | {db(rms):6.1f} dB")
            exit_code = 0
            return 0

        hpss_windows = []
        for spec in args.hpss:
            a, b = spec.split(":", 1)
            hpss_windows.append((float(a), float(b)))

        loop, padded = build_loop(
            mono=mono,
            sr=sr,
            start_s=args.start,
            duration_s=args.duration,
            xfade_s=args.xfade,
            hpss_windows=hpss_windows,
            hpss_margin=args.hpss_margin,
            wiener_alpha=args.wiener_alpha,
            wiener_floor=args.wiener_floor,
            lpf_hz=args.lpf_hz,
            high_cut_db=args.high_cut_db,
            deharsh_thresh_rel_db=args.deharsh_thresh,
            deharsh_ratio=args.deharsh_ratio,
        )

        rms_val = float(np.sqrt(np.mean(loop**2)))
        peak_val = float(np.max(np.abs(loop)))
        write_mp3(padded, sr, OUT_MP3, bitrate=MP3_BITRATE)

        preview_mp3 = BUILD_DIR / "preview_2x_loop.mp3"
        write_mp3(np.concatenate([loop, loop]), sr, preview_mp3, bitrate=MP3_BITRATE)

        print(
            f"[bgm] BGM_LOOP_PAD = {LOOP_PAD_S}\n"
            f"[bgm] BGM_LOOP_DURATION = {args.duration}\n"
            f"[bgm] start={args.start:.2f}s end_raw={args.start + args.duration + args.xfade:.2f}s "
            f"xfade={args.xfade:.2f}s\n"
            f"[bgm] RMS={db(rms_val):.2f} dBFS | Peak={db(peak_val):.2f} dBFS | "
            f"File={OUT_MP3} ({OUT_MP3.stat().st_size} bytes)\n"
            f"[bgm] 2x preview={preview_mp3} ({preview_mp3.stat().st_size} bytes)"
        )
        verify_mp3_seam(OUT_MP3, args.duration)
        exit_code = 0
        return 0
    except BaseException:
        import traceback

        traceback.print_exc()
        exit_code = 1
        return 1
    finally:
        if used_gpu:
            fast_exit(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
