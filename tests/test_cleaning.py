"""Cas limites qui n'apparaissent pas tous dans l'export réel."""
import unittest

import pandas as pd

from psi import config, fixture
from psi.cleaning import clean_experiences


class TestCleaning(unittest.TestCase):
    def test_selection_vide(self):
        source = pd.DataFrame([fixture.row(0)]).iloc[:0]
        clean, conflicts, report = clean_experiences(source)
        self.assertEqual(clean.shape, (0, 18))
        self.assertTrue(conflicts.empty)
        self.assertEqual(report["couverture_aspects"][config.ASPECTS[0]]["proportion"], None)

    def test_versions_et_permutation(self):
        rows = fixture.fixture_rows(10)
        # Même récit mais autre identifiant, et trois types de conflits.
        rows += [dict(rows[0], experience_id="autre"), dict(rows[5], title="contradiction"),
                 dict(rows[6], first_response_date="2025-07-20"),
                 dict(rows[7], status="autre statut"), dict(rows[1], experience_id=None)]
        source = pd.DataFrame(rows)
        clean, conflicts, report = clean_experiences(source)
        other, isolated, second = clean_experiences(source.sample(frac=1, random_state=config.SEED))
        pd.testing.assert_frame_equal(clean, other)
        pd.testing.assert_frame_equal(conflicts, isolated)
        self.assertEqual(report, second)
        self.assertEqual(report["copies_strictes_supprimees"], 1)
        self.assertEqual(report["versions_supplementaires_supprimees"], 1)
        self.assertEqual(report["experiences_isolees"], 3)
        self.assertEqual(report["lignes_sans_identifiant"], 1)
        self.assertEqual(len(conflicts), 7)
        self.assertEqual(len(clean), 8)
        self.assertEqual(clean.set_index("experience_id").loc["X0003", "status"], "Répondu")
        self.assertIn("autre", clean.experience_id.tolist())

    def test_dates_absences_et_normalisation(self):
        source = pd.DataFrame([
            fixture.row(0, title="  E\u0301cran : je n’aime pas  ", accessibility="  ",
                        first_response_date="2025-01-10", channel="Accueil,Accueil"),
            fixture.row(1, first_response_date="2025-02-01", sentiment="inconnu"),
            fixture.row(2, first_response_date="2025-02-31", channel="En ligne, Accueil"),
            fixture.row(3, published_date=None, first_response_date=None, channel=None),
        ])
        clean, _, report = clean_experiences(source)
        self.assertEqual(clean.title.iloc[0], "Écran : je n’aime pas")
        self.assertTrue(pd.isna(clean.accessibility.iloc[0]))
        self.assertEqual(clean.response_delay_days.iloc[0], 0)
        self.assertTrue(clean.response_delay_days.iloc[1:].isna().all())
        self.assertEqual(report["chronologie_avant"]["reponse_avant_publication"], 1)
        self.assertEqual(report["dates_invalides_avant"]["first_response_date"], 1)
        self.assertEqual(report["modalites_inattendues"]["sentiment"], {"inconnu": 1})
        self.assertEqual(report["experiences_multicanales"], 1)
