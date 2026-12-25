"""Disjoint source denominators for the release subset."""
from collections import Counter
import unittest

from .nss_subset import category, matrix, opportunity, summary


class NssSubsetTest(unittest.TestCase):
    def test_distinct_histories(self):
        row = dict(no_nss_solution='False', no_astro_two_body='True',
                   new_source='False', prior_photometry='False')
        self.assertEqual(category(row), ('other','previous_empty'))
        row.update(prior_photometry='True', no_astro_two_body='False')
        self.assertEqual(category(row), ('astrometric','previous_used'))
        with self.assertRaises(AssertionError):
            category(dict(row, no_nss_solution='True'))
        row.update(no_nss_solution='True', no_astro_two_body='True',
                   new_source='True', prior_photometry='False')
        self.assertEqual(category(row), ('absent','new'))

    def test_coverage_mask(self):
        row = dict(searched='0',primary_scale='proxy')
        self.assertEqual(opportunity(row),'no_data')
        row.update(searched='1',window_positive_draws='0')
        self.assertEqual(opportunity(row),'proxy')
        row.update(primary_scale='FLAME')
        self.assertEqual(opportunity(row),'no_positive_draw')
        row.update(window_positive_draws='16',window_observable_draws='0')
        self.assertEqual(opportunity(row),'missed')
        row.update(window_observable_draws='1',window_repeat_draws='0')
        self.assertEqual(opportunity(row),'one_cycle')
        row.update(window_repeat_draws='1')
        self.assertEqual(opportunity(row),'multiple_cycles')

    def test_unique_stars(self):
        row = dict(searched='6',primary_scale='FLAME',window_positive_draws='38',
                   window_observable_draws='12',window_repeat_draws='10',
                   n_caution='0',n_review='2', positive_single='4',
                   positive_stack='2',positive_bls='1',positive_window='0')
        a = summary(row)
        self.assertEqual((a['pairs'],a['single'],a['periodic'],a['either'],a['priority']), (6,1,1,1,1))
        bins = {('absent','new'):Counter(a), ('other','previous_empty'):Counter(a)}
        tests = {(q['nss'],q['history']):q for q in matrix(bins)}
        self.assertEqual(len(tests),16)
        self.assertEqual(tests['all','all']['targets'],2)
        self.assertEqual(tests['absent','previous_used']['targets'],0)
        self.assertEqual(tests['other','all']['covered'],1)
