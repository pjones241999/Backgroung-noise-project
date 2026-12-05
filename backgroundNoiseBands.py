"""Compute calibrated minute-level background-noise time series for 50 Hz frequency bands from WAV files."""

import argparse
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser(
        description="Compute background noise time series for multiple 50 Hz bands from a folder of .wav files."
    )
    p.add_argument(
        "folder",
        type=str,
        help="Path to folder containing .wav files (e.g. /Users/you/Downloads/my_wavs)",
    )
    p.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip showing sanity-check plots",
    )
    return p.parse_args()

def parse_start_time_from_filename(fname: str):
    """Parse recording start datetime from filename. Supports:
    - YYYYMMDD_HHMMSS_... (e.g. 20240121_163045_rest.wav)
    - XXXX.YYMMDDHHMMSS (e.g. prefix.240121163045.wav)
    """
    parts = fname.split("_")
    if len(parts) >= 2:
        date_part, time_part = parts[0], parts[1]
        if (
            len(date_part) == 8
            and date_part.isdigit()
            and len(time_part) == 6
            and time_part.isdigit()
        ):
            return pd.to_datetime(
                f"{date_part}_{time_part}", format="%Y%m%d_%H%M%S"
            )

    if "." in fname:
        after_dot = fname.split(".")[-1]
        if len(after_dot) == 12 and after_dot.isdigit():
            return pd.to_datetime(after_dot, format="%y%m%d%H%M%S")

    raise ValueError(f"Could not parse datetime from filename '{fname}'")

args = parse_args()
wav_folder = Path(args.folder).resolve()
if not wav_folder.is_dir():
    raise SystemExit(f"Not a directory: {wav_folder}")

print("Setting input folder of .wav files...")

wav_files = sorted(
    f for f in wav_folder.glob("*.wav")
    if not f.name.startswith("._")
)
print(f"Found {len(wav_files)} wav files.")

nperseg = 2048
noverlap = nperseg // 2
print("Setting FFT window parameters...")

secondsSample = 60
frequencySample = 5
print("Setting the downsampling controls...")

bands = [(lo, lo + 50) for lo in range(50, 400, 50)]
maxFreq = max(hi for _, hi in bands)

minPSD, maxPSD = 40, 110

dbSensitivity = -169
fullScaleVolts = 2.5
adcBits = 16
print("Setting the calibration parameters...")

vPeruPa = 10 ** (dbSensitivity / 20)
vPerCount = fullScaleVolts / (2 ** (adcBits - 1))
uPaPerCount = vPerCount / vPeruPa

all_band_dfs = {band: [] for band in bands}

for wav_path in wav_files:
    print(f"\n=== Processing {wav_path.name} ===")

    fname = wav_path.stem
    rec_start = parse_start_time_from_filename(fname)
    print(f"Parsed start time from filename: {rec_start}")

    fs, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = data[:, 0]
    print(f"Reading the .wav file... fs = {fs} Hz, n_samples = {len(data)}")

    datauPa = data.astype(np.float32) * uPaPerCount
    print("Converting counts into µPa...")

    print("Decimating audio to reduce memory usage...")

    target_fs = 4 * maxFreq
    decim_factor = int(fs // target_fs)
    if decim_factor < 1:
        decim_factor = 1

    if decim_factor > 1:
        datauPa_ds = signal.decimate(
            datauPa,
            decim_factor,
            ftype="fir",
            zero_phase=True
        )
        fs_ds = fs / decim_factor
        print(f"Decimated from fs={fs} Hz to fs={fs_ds:.1f} Hz (factor={decim_factor})")
    else:
        datauPa_ds = datauPa
        fs_ds = fs
        print("No decimation applied (fs already low enough).")

    print("Computing the spectrogram on downsampled data...")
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
    print("Converting to dB re 1 µPa²/Hz...")

    dt = times[1] - times[0]
    stepBinsT = max(1, int(secondsSample / dt))
    timesds = times[::stepBinsT]
    Sxxdbds = Sxxdb[:, ::stepBinsT]
    print(
        f"Downsampling time... original dt={dt:.3f}s, "
        f"stepBinsT={stepBinsT}, n_time_out={len(timesds)}"
    )

    df = f[1] - f[0]
    step_bins_f = max(1, int(frequencySample / df))
    f_ds = f[::step_bins_f]
    Sxxdbds = Sxxdbds[::step_bins_f, :]
    print(
        f"Downsampling frequency... original df={df:.3f}Hz, "
        f"step_bins_f={step_bins_f}, n_freq_out={len(f_ds)}"
    )

    Sxx_lin_ds = 10 ** (Sxxdbds / 10.0)

    if len(f_ds) > 1:
        df_ds = f_ds[1] - f_ds[0]
    else:
        df_ds = 1.0

    datetimes = rec_start + pd.to_timedelta(timesds, unit="s")

    print("Computing band-integrated noise levels for each 50 Hz band...")
    for band_lo, band_hi in bands:
        band_mask = (f_ds >= band_lo) & (f_ds < band_hi)

        if not np.any(band_mask):
            print(f"Warning: no frequency bins found for band {band_lo}-{band_hi} Hz")
            noise_db = np.full(len(timesds), np.nan)
        else:
            band_power = np.sum(Sxx_lin_ds[band_mask, :], axis=0) * df_ds
            noise_db = 10 * np.log10(band_power + 1e-30)

        noise_df = pd.DataFrame({
            "filename": wav_path.name,
            "band_low_hz": band_lo,
            "band_high_hz": band_hi,
            "datetime": datetimes,
            "time_sec_from_start": timesds,
            "time_hours_from_start": timesds / 3600.0,
            "noise_db": noise_db,
        })
        noise_df["date"] = noise_df["datetime"].dt.date
        noise_df["time_of_day"] = noise_df["datetime"].dt.time

        all_band_dfs[(band_lo, band_hi)].append(noise_df)

if wav_files:
    for band_lo, band_hi in bands:
        band_key = (band_lo, band_hi)
        if all_band_dfs[band_key]:
            band_df = pd.concat(all_band_dfs[band_key], ignore_index=True)
            band_df = band_df.sort_values("datetime")

            out_csv = wav_folder / f"{wav_folder.name}_{band_lo}_{band_hi}Hz.csv"
            band_df.to_csv(out_csv, index=False)
            print(f"Saved {band_lo}-{band_hi} Hz band time series to {out_csv}")

            if not args.no_plot:
                plt.figure(figsize=(12, 3))
                plt.plot(
                    band_df["datetime"],
                    band_df["noise_db"],
                    linewidth=0.5
                )
                plt.xlabel("Datetime")
                plt.ylabel("Band level (dB re 1 µPa²)")
                plt.title(f"Background noise level ({band_lo}-{band_hi} Hz)")
                plt.tight_layout()
                plt.show()
else:
    print("No wav files found to process.")
