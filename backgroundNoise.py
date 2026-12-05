"""Compute a calibrated minute-level broadband background-noise time series from WAV files in a folder."""

import argparse
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser(description="Compute background noise time series from a folder of .wav files.")
    p.add_argument(
        "folder",
        type=str,
        help="Path to folder containing .wav files (e.g. /Users/you/Downloads/my_wavs)",
    )
    p.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip showing the sanity-check plot (useful on headless or when running in background)",
    )
    return p.parse_args()

args = parse_args()
wav_folder = Path(args.folder).resolve()
if not wav_folder.is_dir():
    raise SystemExit(f"Not a directory: {wav_folder}")

print('Setting input folder of .wav files...')

wav_files = sorted(
    f for f in wav_folder.glob("*.wav")
    if not f.name.startswith("._")
)
print(f"Found {len(wav_files)} wav files.")

nperseg = 2048
noverlap = nperseg // 2
print('Setting FFT window parameters...')

secondsSample = 60
frequencySample = 5
print('Setting the downsampling controls...')

minFreq, maxFreq = 0, 250
minPSD, maxPSD = 40, 110

dbSensitivity = -169
fullScaleVolts = 2.5
adcBits = 16
print('Setting the calibration parameters...')

vPeruPa = 10**(dbSensitivity / 20)
vPerCount = fullScaleVolts / (2**(adcBits - 1))
uPaPerCount = vPerCount / vPeruPa

all_noise_dfs = []

def parse_start_time_from_filename(fname: str):
    """Parse recording start datetime from filename. Supports:
    - YYYYMMDD_HHMMSS_... (e.g. 20240121_163045_rest.wav)
    - XXXX.YYMMDDHHMMSS (e.g. prefix.240121163045.wav)
    """

    parts = fname.split("_")
    if len(parts) >= 2:
        date_part, time_part = parts[0], parts[1]
        if len(date_part) == 8 and date_part.isdigit() and len(time_part) == 6 and time_part.isdigit():
            return pd.to_datetime(f"{date_part}_{time_part}", format="%Y%m%d_%H%M%S")

    if "." in fname:
        after_dot = fname.split(".")[-1]
        if len(after_dot) == 12 and after_dot.isdigit():
            return pd.to_datetime(after_dot, format="%y%m%d%H%M%S")
    raise ValueError(f"Could not parse datetime from filename '{fname}'")

for wav_path in wav_files:
    print(f"\n=== Processing {wav_path.name} ===")

    fname = wav_path.stem
    try:
        rec_start = parse_start_time_from_filename(fname)
        print(f"Parsed start time from filename: {rec_start}")
    except ValueError as e:
        raise

    fs, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = data[:, 0]
    print(f'Reading the .wav file... fs = {fs} Hz, n_samples = {len(data)}')

    datauPa = data.astype(np.float32) * uPaPerCount
    print('Converting counts into µPa...')

    print('Decimating audio to reduce memory usage...')

    max_freq_interest = maxFreq
    target_fs = 4 * max_freq_interest

    decim_factor = int(fs // target_fs)
    if decim_factor < 1:
        decim_factor = 1

    if decim_factor > 1:
        datauPa_ds = signal.decimate(
            datauPa,
            decim_factor,
            ftype='fir',
            zero_phase=True
        )
        fs_ds = fs / decim_factor
        print(f'Decimated from fs={fs} Hz to fs={fs_ds:.1f} Hz (factor={decim_factor})')
    else:
        datauPa_ds = datauPa
        fs_ds = fs
        print('No decimation applied (fs already low enough).')

    print('Computing the spectrogram on downsampled data...')
    f, times, Sxx = signal.spectrogram(
        datauPa_ds,
        fs=fs_ds,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="density",
        mode="psd"
    )

    Sxxdb = 10 * np.log10(Sxx + 1e-30)
    print('Converting to dB re 1 µPa²/Hz...')

    dt = times[1] - times[0]
    stepBinsT = max(1, int(secondsSample / dt))
    timesds = times[::stepBinsT]
    Sxxdbds = Sxxdb[:, ::stepBinsT]
    print(f'Downsampling time... original dt={dt:.3f}s, stepBinsT={stepBinsT}, n_time_out={len(timesds)}')

    df = f[1] - f[0]
    step_bins_f = max(1, int(frequencySample / df))
    f_ds = f[::step_bins_f]
    Sxxdbds = Sxxdbds[::step_bins_f, :]
    print(f'Downsampling frequency... original df={df:.3f}Hz, step_bins_f={step_bins_f}, n_freq_out={len(f_ds)}')

    print('Computing band-integrated noise level...')
    band_mask = (f_ds >= minFreq) & (f_ds <= maxFreq)

    S_band_db = Sxxdbds[band_mask, :]
    S_band_lin = 10**(S_band_db / 10.0)

    if len(f_ds) > 1:
        df_ds = f_ds[1] - f_ds[0]
    else:
        df_ds = 1.0

    band_power = np.sum(S_band_lin, axis=0) * df_ds
    noise_db = 10 * np.log10(band_power + 1e-30)

    datetimes = rec_start + pd.to_timedelta(timesds, unit="s")

    noise_df = pd.DataFrame({
        "filename": wav_path.name,
        "datetime": datetimes,
        "time_sec_from_start": timesds,
        "time_hours_from_start": timesds / 3600.0,
        "noise_db": noise_db
    })
    noise_df["date"] = noise_df["datetime"].dt.date
    noise_df["time_of_day"] = noise_df["datetime"].dt.time

    all_noise_dfs.append(noise_df)

if all_noise_dfs:
    all_noise_df = pd.concat(all_noise_dfs, ignore_index=True)
    all_noise_df = all_noise_df.sort_values("datetime")

    out_csv = wav_folder / f"{wav_folder.name}_1.csv"
    all_noise_df.to_csv(out_csv, index=False)
    print(f"\nSaved background noise time series for ALL files to {out_csv}")

    plt.figure(figsize=(12, 3))
    plt.plot(
        all_noise_df["datetime"],
        all_noise_df["noise_db"],
        linewidth=0.5
    )
    plt.xlabel("Datetime")
    plt.ylabel("Band level (dB re 1 µPa²)")
    plt.title(f"Background noise level ({minFreq}-{maxFreq} Hz) across all files")
    plt.tight_layout()
    if not args.no_plot:
        plt.show()
else:
    print("No wav files found to process.")
