"""Compute calibrated 5-minute Leq background-noise time series
for 50 Hz frequency bands from WAV files.

Analyzes 5 minutes of audio every 30 minutes.
Each SPL value represents the equivalent average sound
pressure level (Leq) over the entire 5-minute window.
"""

import argparse
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Compute 5-minute average background noise levels "
            "every 30 minutes for multiple 50 Hz bands."
        )
    )
    p.add_argument(
        "folder",
        type=str,
        help="Path to folder containing .wav files",
    )
    p.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip showing sanity-check plots",
    )
    return p.parse_args()


def parse_start_time_from_filename(fname: str):
    """Parse recording start datetime from filename.

    Supports:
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
                f"{date_part}_{time_part}",
                format="%Y%m%d_%H%M%S"
            )

    if "." in fname:
        after_dot = fname.split(".")[-1]

        if len(after_dot) == 12 and after_dot.isdigit():
            return pd.to_datetime(
                after_dot,
                format="%y%m%d%H%M%S"
            )

    raise ValueError(
        f"Could not parse datetime from filename '{fname}'"
    )


# ---------------------------------------------------------
# INPUT PARAMETERS
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# SPECTROGRAM PARAMETERS
# ---------------------------------------------------------

nperseg = 2048
noverlap = nperseg // 2

print("Setting FFT window parameters...")


# ---------------------------------------------------------
# SAMPLING SCHEDULE
# ---------------------------------------------------------

capture_duration = 5 * 60       # 5-minute capture window
capture_interval = 30 * 60      # Capture every 30 minutes

frequencySample = 5             # Frequency downsampling in Hz

print("Setting sampling schedule...")
print(f"Capture duration: {capture_duration / 60:.1f} minutes")
print(f"Capture interval: {capture_interval / 60:.1f} minutes")


# ---------------------------------------------------------
# FREQUENCY BANDS
# ---------------------------------------------------------

bands = [(lo, lo + 50) for lo in range(50, 400, 50)]

maxFreq = max(hi for _, hi in bands)

print(f"Frequency bands: {bands}")


# ---------------------------------------------------------
# CALIBRATION PARAMETERS
# ---------------------------------------------------------

minPSD, maxPSD = 40, 110

dbSensitivity = -169
fullScaleVolts = 2.5
adcBits = 16

print("Setting calibration parameters...")

vPeruPa = 10 ** (dbSensitivity / 20)

vPerCount = fullScaleVolts / (2 ** (adcBits - 1))

uPaPerCount = vPerCount / vPeruPa


# ---------------------------------------------------------
# STORAGE FOR RESULTS
# ---------------------------------------------------------

all_band_dfs = {
    band: [] for band in bands
}


# ---------------------------------------------------------
# PROCESS WAV FILES
# ---------------------------------------------------------

for wav_path in wav_files:

    print(f"\n=== Processing {wav_path.name} ===")

    fname = wav_path.stem

    rec_start = parse_start_time_from_filename(fname)

    print(f"Parsed start time from filename: {rec_start}")


    # -----------------------------------------------------
    # READ WAV FILE
    # -----------------------------------------------------

    fs, data = wavfile.read(wav_path)

    if data.ndim > 1:
        data = data[:, 0]

    print(
        f"Reading WAV file... fs = {fs} Hz, "
        f"n_samples = {len(data)}"
    )

    # Convert ADC counts to microPascals

    datauPa = data.astype(np.float32) * uPaPerCount

    print("Converting counts into µPa...")


    # -----------------------------------------------------
    # SELECT 5-MINUTE WINDOWS EVERY 30 MINUTES
    # -----------------------------------------------------

    print(
        "Selecting 5-minute recording windows "
        "every 30 minutes..."
    )

    total_duration = len(datauPa) / fs

    window_starts = np.arange(
        0,
        total_duration,
        capture_interval
    )

    selected_segments = []

    for start_time in window_starts:

        end_time = start_time + capture_duration

        # Skip incomplete windows at the end of recordings

        if end_time > total_duration:

            print(
                f"Skipping incomplete window starting at "
                f"{start_time / 60:.1f} minutes"
            )

            continue

        start_idx = int(start_time * fs)
        end_idx = int(end_time * fs)

        segment = datauPa[start_idx:end_idx]

        selected_segments.append(
            (start_time, segment)
        )

    print(
        f"Selected {len(selected_segments)} "
        f"complete 5-minute recording windows."
    )


    # -----------------------------------------------------
    # DECIMATION PARAMETERS
    # -----------------------------------------------------

    print("Setting decimation parameters...")

    target_fs = 4 * maxFreq

    decim_factor = max(
        1,
        int(fs // target_fs)
    )


    # -----------------------------------------------------
    # PROCESS EACH 5-MINUTE WINDOW
    # -----------------------------------------------------

    for window_start, segment in selected_segments:

        print(
            f"\nProcessing window: "
            f"{window_start / 60:.1f} to "
            f"{(window_start + capture_duration) / 60:.1f} minutes"
        )

        # -------------------------------------------------
        # DECIMATE AUDIO
        # -------------------------------------------------

        if decim_factor > 1:

            segment_ds = signal.decimate(
                segment,
                decim_factor,
                ftype="fir",
                zero_phase=True
            )

            fs_ds = fs / decim_factor

        else:

            segment_ds = segment
            fs_ds = fs

        print(
            f"Decimated sampling frequency: {fs_ds:.1f} Hz"
        )


        # -------------------------------------------------
        # COMPUTE SPECTROGRAM
        # -------------------------------------------------

        f, times, Sxx = signal.spectrogram(
            segment_ds,
            fs=fs_ds,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            scaling="density",
            mode="psd"
        )

        Sxxdb = 10 * np.log10(Sxx + 1e-30)

        print("Computed spectrogram for 5-minute window...")


        # -------------------------------------------------
        # DOWNSAMPLE FREQUENCY
        # -------------------------------------------------

        df = f[1] - f[0]

        step_bins_f = max(
            1,
            int(frequencySample / df)
        )

        f_ds = f[::step_bins_f]

        Sxxdb_ds = Sxxdb[::step_bins_f, :]

        print(
            f"Frequency resolution: {df:.3f} Hz, "
            f"frequency step: {step_bins_f}, "
            f"output bins: {len(f_ds)}"
        )


        # -------------------------------------------------
        # CONVERT BACK TO LINEAR POWER
        # -------------------------------------------------

        Sxx_lin_ds = 10 ** (Sxxdb_ds / 10.0)

        if len(f_ds) > 1:

            df_ds = f_ds[1] - f_ds[0]

        else:

            df_ds = 1.0


        # -------------------------------------------------
        # WINDOW TIMESTAMP
        # -------------------------------------------------

        # Assign timestamp to the midpoint of the
        # 5-minute recording window.

        absolute_time = (
            window_start + capture_duration / 2
        )

        datetime_value = (
            rec_start
            + pd.to_timedelta(
                absolute_time,
                unit="s"
            )
        )


        # -------------------------------------------------
        # CALCULATE 5-MINUTE LEQ FOR EACH FREQUENCY BAND
        # -------------------------------------------------

        print(
            "Computing 5-minute average SPL "
            "for each frequency band..."
        )

        for band_lo, band_hi in bands:

            band_mask = (
                (f_ds >= band_lo)
                & (f_ds < band_hi)
            )

            if not np.any(band_mask):

                print(
                    f"Warning: no frequency bins found for "
                    f"{band_lo}-{band_hi} Hz"
                )

                noise_db = np.nan

            else:

                # Integrate PSD across frequency
                # to obtain band power for every time bin.

                band_power = (
                    np.sum(
                        Sxx_lin_ds[band_mask, :],
                        axis=0
                    ) * df_ds
                )

                # Average LINEAR power across all
                # spectrogram time bins in the full
                # 5-minute recording window.

                mean_band_power = np.mean(band_power)

                # Convert average power to dB SPL.

                noise_db = 10 * np.log10(
                    mean_band_power + 1e-30
                )


            # -------------------------------------------------
            # STORE ONE VALUE PER 5-MINUTE WINDOW
            # -------------------------------------------------

            noise_df = pd.DataFrame({

                "filename": [wav_path.name],

                "band_low_hz": [band_lo],

                "band_high_hz": [band_hi],

                "datetime": [datetime_value],

                "time_sec_from_start": [absolute_time],

                "time_hours_from_start": [
                    absolute_time / 3600.0
                ],

                "noise_db": [noise_db],

            })

            noise_df["date"] = (
                noise_df["datetime"].dt.date
            )

            noise_df["time_of_day"] = (
                noise_df["datetime"].dt.time
            )

            all_band_dfs[
                (band_lo, band_hi)
            ].append(noise_df)

            print(
                f"  {band_lo}-{band_hi} Hz: "
                f"{noise_db:.2f} dB"
            )


# ---------------------------------------------------------
# EXPORT CSV FILES AND PLOT RESULTS
# ---------------------------------------------------------

if wav_files:

    for band_lo, band_hi in bands:

        band_key = (band_lo, band_hi)

        if all_band_dfs[band_key]:

            band_df = pd.concat(
                all_band_dfs[band_key],
                ignore_index=True
            )

            band_df = band_df.sort_values(
                "datetime"
            )

            out_csv = (
                wav_folder
                / f"{wav_folder.name}_{band_lo}_{band_hi}Hz.csv"
            )

            band_df.to_csv(
                out_csv,
                index=False
            )

            print(
                f"Saved {band_lo}-{band_hi} Hz "
                f"band time series to {out_csv}"
            )


            # -------------------------------------------------
            # PLOT RESULTS
            # -------------------------------------------------

            if not args.no_plot:

                plt.figure(figsize=(12, 3))

                plt.plot(
                    band_df["datetime"],
                    band_df["noise_db"],
                    linewidth=0.8,
                    marker="o",
                    markersize=3
                )

                plt.xlabel("Datetime")

                plt.ylabel(
                    "5-minute Leq (dB re 1 µPa²)"
                )

                plt.title(
                    f"5-minute Background Noise Leq "
                    f"({band_lo}-{band_hi} Hz)"
                )

                plt.tight_layout()

                plt.show()

else:

    print("No WAV files found to process.")

print("\nProcessing complete.")
