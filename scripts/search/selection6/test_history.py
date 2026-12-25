"""Non-identical archival templates and primary/periodic cross-matches."""
import unittest

from .prior_events import compare, state


class Matching(unittest.TestCase):
    def setUp(self):
        self.old = dict(source_id='5885385607645725312', prior_tic='100', sector='12',
                        kind='single', old_width_days='0.25', old_btjd='100.0')
        self.new = dict(source_id=self.old['source_id'], tic_id='100', sector='12',
                        kind='single', duration_days='0.15', center_btjd='100.125',
                        event_id='a', score='9', priority='caution')
        self.covered = dict(tic_id='100', searched='1', usable_sectors='12', blind_single='True')

    def test_identity(self):
        for field, value in [('tic_id','99'), ('source_id','5885385607645725313'),
                             ('sector','3'), ('kind','periodic')]:
            self.assertIsNone(compare(self.old, {**self.new, field:value}))

    def test_unequal_width(self):
        self.assertTrue(compare(self.old, self.new)['match'])
        self.new['center_btjd'] = '100.125001'
        self.assertFalse(compare(self.old, self.new)['match'])

    def test_fold_drift(self):
        self.old.update(kind='periodic', old_period_days='10', sector='')
        self.new.update(kind='window', period_days='10.001', sector='', center_btjd='1100')
        match = compare(self.old, self.new)
        self.assertTrue(match['match'])
        self.assertAlmostEqual(match['at_new_days'], 0.)
        self.assertAlmostEqual(match['at_old_days'], -.1)
        self.new.update(center_btjd='1100.2', period_days='10.002')
        self.assertFalse(compare(self.old, self.new)['match'])

    def test_period_alias(self):
        self.old.update(kind='periodic', old_period_days='10', sector='')
        self.new.update(kind='periodic', period_days='20', sector='', center_btjd='140')
        self.assertFalse(compare(self.old, self.new)['match'])

    def test_observability(self):
        self.assertFalse(state(self.old, self.covered))
        for k, v, code in [('searched','0','no_coverage'), ('tic_id','97','changed_tic'),
                           ('usable_sectors','112','sector_unavailable'),
                           ('blind_single','False','no_blind_search')]:
            self.assertEqual(state(self.old, {**self.covered,k:v}), code)
