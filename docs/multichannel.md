# Binaural export for Equalizer APO

This export takes 1 to 32 discrete PCM inputs in playback channel order. Each input has a fixed speaker direction. ASH applies the selected room, listener and EQ settings when generating the BRIRs. Equalizer APO convolves each input with a left and right filter and sums the results to outputs 1 and 2.

For object audio or ambisonics, render the source to speaker feeds first. A channel count alone does not specify the speaker positions.

## Export and use

1. Under **Binaural Simulation Export**, select **Options** and choose Low, Medium or High resolution. MHR is reserved for SOFA. Clear other output formats if you only want the APO files.
2. In **Audio Format**, match the playback device sample rate (44.1, 48 or 96 kHz). The filter bank always uses 32-bit floating point, independent of device bit depth.
3. Under **Binaural Simulation Export > Equalizer APO**, enable the export and set the number of input feeds. Leave the layout field empty for the preset or select a CSV. Start processing on the **Export** tab.
4. The log shows the resulting folder under `ASH-Outputs/E-APO-Configs/Multichannel`. Keep `Binaural.txt`, `BRIR.wav` and `channels.csv` together. Repeated exports use numbered folders so an active filter stays intact.
5. In Equalizer APO Configuration Editor, select the intended playback device and include the exported `Binaural.txt` in the post-mix stage. Use a folder readable by the Windows audio service, such as a subfolder of the Equalizer APO configuration directory. Enable only one binaural processor for the device. Quick Config remains separate.

The [Equalizer APO configuration](https://sourceforge.net/p/equalizerapo/wiki/Configuration%20reference/) uses numbered inputs, including on devices with no speaker mask. It runs when the post-mix stage has at least the requested input count, at least two outputs and the matching rate. Otherwise it passes audio through. A smaller layout uses the first N slots of a wider stream. Remaining physical outputs through 32 are muted during processing. A mono feed therefore needs a stereo or wider playback device.

The preamp applies -10 log10(N) dB to the duplicated feeds for summation headroom. Correlated signals can still clip. Adjust the preamp in the configuration if needed.

## Channel order

The presets use the first N entries of the following layout for 8 to 32 inputs. Azimuth is positive to the right, elevation positive upwards. All angles are in degrees.

| Inputs | Azimuths in order | Elevation |
| --- | --- | --- |
| 1 to 8 | -30, 30, 0, 0, -135, 135, -90, 90 | 0 |
| 9 to 16 | -45, 45, -135, 135, -90, 90, 0, 180 | 30 |
| 17 to 24 | -45, 45, -135, 135, -90, 90, 0, 180 | -30 |
| 25 to 32 | -60, 60, -120, 120, -150, 150, -15, 15 | 0 |

The first eight slots are left, right, center, LFE, back left, back right, side left and side right. LFE shares the center direction and expects an already band-limited signal. Smaller presets use mono center, stereo, 3.0, quad, 5.0, 5.1 or 6.1 (back center followed by the sides).

A custom UTF-8 CSV has the header `azimuth,elevation` and one row per input. Use azimuths from -180 to 180 and elevations from -90 to 90. The [16-input example](layout-16.csv) places eight speakers at ear level and four each above and below. ASH selects the nearest processed direction by angular distance. Multiple inputs may share a direction. The generated `channels.csv` records both requested and actual angles, plus the one-based WAV columns for each ear. A 32-input export has 64 filter channels.

## Verification

Install the root requirements in a clean Python environment. Run the offline suite from the repository root.

```sh
python -m unittest discover -s tests -p test_multichannel.py
```

The optional Windows check requires a dedicated virtual cable, equal playback and recording channel counts, and the exported configuration active only on playback. Disable physical monitoring, other processing and unrelated streams. Use `python -m sounddevice` to identify the two Windows WASAPI indices. For example, for playback index 10 and recording index 11, with the three export files in a folder called `32ch`, run

```sh
python tests/verify_eapo.py 32ch --playback 10 --recording 11
```

The check sends isolated impulses and simultaneous test signals. It compares both recorded ears to direct convolution with the exported WAV, fitting one transport delay and one gain for the whole recording. It checks unused outputs for leakage and leaves the system configuration unchanged. The tolerance assumes a clean, sample-synchronous cable with at least 24-bit precision.
