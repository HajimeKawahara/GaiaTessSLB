"""Audit entry points must retain distinct names in the saved validation report."""
import unittest

from .crosscheck import additional_checks


class CheckNames(unittest.TestCase):
    def test_inputs(self):
        methods=list(additional_checks())
        unique=dict(methods)
        self.assertEqual(len(unique),len(methods))
        self.assertTrue(all(isinstance(key,str) and key and callable(fn) for key,fn in methods))
        self.assertIn('detector_profiles',unique)
        self.assertIn('direct_profiles',unique)
        self.assertIn('opportunity_review',unique)
