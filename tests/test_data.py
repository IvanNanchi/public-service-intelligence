import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from psi import config, data, fixture


class TestStructure(unittest.TestCase):
    def test_selection(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "fictif.csv"
            fixture.write_fixture(p, n=10)
            before = p.read_bytes()
            frame = data.load_selected(p)
            self.assertEqual(frame.shape, (12, 17))
            self.assertEqual(list(frame), list(data.COLUMN_MAP.values()))
            self.assertEqual(frame.channel.iloc[0], "Guichet, Internet")
            self.assertEqual(len(data.data_dictionary(frame)), 17)
            self.assertEqual(p.read_bytes(), before)

    def test_colonne_manquante(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "test.csv"
            pd.DataFrame(columns=["Titre"]).to_csv(p, index=False, sep=";")
            with self.assertRaisesRegex(ValueError, "Ressenti usager"):
                data.check_header(p)

    def test_chemins(self):
        self.assertNotEqual(config.run_paths("quick", "v1"), config.run_paths("full", "v1"))
        with self.assertRaises(ValueError):
            config.run_paths("quick", "../v1")
