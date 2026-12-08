"""Smoke-test text imports with synthetic data only (no measured spectra)."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from ftir_core import read_ftir_file


class FtirImportTests(TestCase):
    def write_sample(self, suffix, content):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        path = Path(workspace.name) / f"sample{suffix}"
        path.write_text(content, encoding="utf-8")
        return path

    def test_explicit_percent_transmittance_keeps_low_values(self):
        path = self.write_sample(".txt", "##YUNITS=%T\n4000 0.5\n3998 1.0\n")
        result = read_ftir_file(path)
        self.assertEqual(list(result.columns), ["Wavenumber", "Transmittance"])
        self.assertEqual(result["Wavenumber"].tolist(), [3998, 4000])
        np.testing.assert_allclose(result["Transmittance"], [1.0, 0.5])

    def test_explicit_absorbance_converts_to_percent_transmittance(self):
        path = self.write_sample(".csv", "##YUNITS=Abs\n4000,0\n3998,1\n3996,2e0\n")
        result = read_ftir_file(path)
        self.assertEqual(result["Wavenumber"].tolist(), [3996, 3998, 4000])
        np.testing.assert_allclose(result["Transmittance"], [1, 10, 100])

    def test_empty_numeric_data_is_rejected(self):
        path = self.write_sample(".dat", "##YUNITS=%T\nWavenumber Intensity\n")
        with self.assertRaisesRegex(ValueError, "No valid FTIR numeric data"):
            read_ftir_file(path)
