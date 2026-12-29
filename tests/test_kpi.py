"""Vérifier les dénominateurs et les bornes calendaires sur de petits exemples."""
import unittest

import pandas as pd

from psi import fixture, kpi
from psi.cleaning import clean_experiences


class TestKpi(unittest.TestCase):
    def setUp(self):
        rows = [fixture.row(0, channel="A, B, A", accessibility=None),
                fixture.row(1, channel="B", accessibility="Négatif", first_response_date=None),
                fixture.row(2, channel="C", accessibility="Positif")]
        self.frame, _, _ = clean_experiences(pd.DataFrame(rows))

    def test_canaux_et_denominateurs(self):
        source = self.frame
        selected = kpi.apply_filters(source, channel=["A", "B"])
        stats = kpi.summary(selected)
        self.assertEqual(stats["n"], 2)
        self.assertEqual(stats["negative_share"], 0.5)
        self.assertEqual(stats["answered_share"], 0.5)
        self.assertEqual(stats["median_delay"], 5)
        aspect = kpi.aspect_table(selected).iloc[0]
        self.assertEqual((aspect.annotation_rate, aspect.negative_share), (0.5, 1))
        self.assertEqual(kpi.group_table(source, "channel").loc["A", "n"], 1)
        present, negative = kpi.cooccurrences(source)
        self.assertEqual((present.iloc[0, 0], negative.iloc[0, 0]), (2, 1))
        self.assertEqual(present.iloc[0, 1], (source.accessibility.notna() & source.information.notna()).sum())

    def test_selection_vide_et_aspect_absent(self):
        empty = kpi.apply_filters(self.frame, channel=["absent"])
        stats = kpi.summary(empty)
        self.assertEqual(stats["n"], 0)
        for key in ["negative_share", "positive_share", "neutral_share", "median_delay", "answered_share"]:
            self.assertTrue(pd.isna(stats[key]))
        self.assertTrue(kpi.aspect_table(self.frame.iloc[:1]).iloc[0][["negative_share"]].isna().all())
        self.assertIsNone(kpi.recent_change(empty))

    def test_six_mois_complets(self):
        dates = pd.to_datetime(["2025-01-01", "2025-02-10", "2025-03-10", "2025-04-10",
                                "2025-05-10", "2025-06-30", "2025-07-12"])
        rows = [fixture.row(i, published_date=date.strftime("%Y-%m-%d")) for i, date in enumerate(dates)]
        frame, _, _ = clean_experiences(pd.DataFrame(rows))
        for end in [6, 7]:  # fin de mois observée ou mois suivant partiel
            result = kpi.recent_change(frame.iloc[:end])
            self.assertEqual(result.fin.unique().tolist(), ["2025-03", "2025-06"])
            self.assertTrue(result.volume.eq(3).all())
        self.assertIsNone(kpi.recent_change(frame.drop(index=2)))
        self.assertIsNone(kpi.recent_change(frame.iloc[1:]))
        self.assertIsNone(kpi.recent_change(frame.iloc[:5]))
