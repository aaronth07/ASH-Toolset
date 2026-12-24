"""Check ASH grid selection, gain, routing and self-contained export files."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from ash_toolset.multichannel import export_eapo, read_layout


class ExportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # Encode elevation, azimuth and ear independently in a small ASH grid.
        self.data = np.zeros((25, 72, 2, 32), dtype=np.float32)
        self.data[:, :, 0, 2] = np.arange(1, 26)[:, None] / 25
        self.data[:, :, 1, 5] = -np.arange(1, 73) / 72

    def export(self, n, res=0, rate=44100, mode="Performance", csv_path=None):
        return export_eapo(self.data, self.root / "filters", read_layout(n, csv_path), res, 10, mode, rate)

    def test_all_counts(self):
        for n in range(1, 33):
            with self.subTest(n=n):
                cfg = self.export(n, res=n % 3)
                config = cfg.read_text()
                self.assertIn(f"inputChannelCount >= {n}", config)
                self.assertIn("Convolution: BRIR.wav", config)
                wav = cfg.with_name("BRIR.wav")
                self.assertEqual(sf.info(wav).subtype, "FLOAT")
                bank, rate = sf.read(wav)
                self.assertEqual((rate, *bank.shape), (44100, 32, 2*n))
                with cfg.with_name("channels.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), n)
                for i, row in enumerate(rows, 1):
                    az, el = int(row["azimuth"]), int(row["elevation"])
                    self.assertEqual(int(row["actual_azimuth"]) % 360, az % 360)
                    self.assertEqual(int(row["actual_elevation"]), el)
                    np.testing.assert_array_equal(bank[:, 2*i-2:2*i], self.data[12+el//5, -az//5].T)
                    self.assertIn(f"ASH{i}L={i} ASH{i}R={i}", config)
                for ear, out in zip("LR", (1, 2)):
                    self.assertIn(f"{out}=" + "+".join(f"ASH{i}{ear}" for i in range(1, n+1)), config)

    def test_order_and_common_gain(self):
        config = export_eapo(self.data, self.root / "16ch", read_layout(16), 0, -10, "Performance", 44100)
        bank, _ = sf.read(config.with_name("BRIR.wav"))
        # Left, right, center, LFE, backs, sides, then the upper ring.
        for index, az in enumerate([-30, 30, 0, 0, -135, 135, -90, 90, -45, 45, -135, 135, -90, 90, 0, 180]):
            pair = self.data[12 if index < 8 else 18, -az//5]
            np.testing.assert_allclose(bank[:, 2*index:2*index+2], pair.T / np.sqrt(10), atol=1e-7)

    def test_layout_and_nearest_processed_direction(self):
        path = self.root / "layout.csv"
        path.write_text("azimuth,elevation\n90,1\n-30,88\n-179,-29\n", encoding="utf-8-sig")
        cfg = self.export(3, csv_path=path)
        bank, _ = sf.read(cfg.with_name("BRIR.wav"))
        expected = self.data[[12, 18, 6], [54, 6, 36]]
        np.testing.assert_array_equal(bank, expected.reshape(6, 32).T)
        self.assertNotIn(str(self.root), cfg.read_text())

    def test_invalid_layout(self):
        path = self.root / "layout.csv"
        for text in ("", "azimuth,elevation\n", "azimuth,elevation\n1,2\n3,4",
                     "azimuth,elevation\nnan,0", "azimuth,elevation\n0,91", "azimuth,elevation\n1"):
            path.write_text(text)
            with self.assertRaises(ValueError):
                self.export(1, csv_path=path)
        for n in (0, 33, True, 1.5):
            with self.assertRaises(ValueError):
                self.export(n)
        for res in (3, -1):
            with self.assertRaises(ValueError):
                self.export(2, res=res)
        self.data[12, 6, 1] = 0
        with self.assertRaises(ValueError):
            self.export(2)
        self.data[12, 6, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            self.export(2)

    def test_resampling(self):
        for rate, mode in [(48000, "Performance"), (96000, "Quality")]:
            cfg = self.export(2, rate=rate, mode=mode)
            bank, sr = sf.read(cfg.with_name("BRIR.wav"))
            self.assertEqual((sr, *bank.shape), (rate, round(32*rate/44100), 4))
            self.assertIn(f"sampleRate == {rate}", cfg.read_text())
            self.assertTrue(np.isfinite(bank).all())

    def test_publish_and_recovery(self):
        first = self.export(32)
        original = first.read_bytes()
        self.assertNotEqual(first, self.export(16))
        self.assertEqual(first.read_bytes(), original)
        before = set(self.root.iterdir())
        with patch.object(sf, "write", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.export(7)
        with self.assertRaises(InterruptedError):
            export_eapo(self.data, self.root / "cancelled", read_layout(16), 0, 0,
                        "Performance", 44100, cancelled=lambda: True)
        self.assertEqual(set(self.root.iterdir()), before)
