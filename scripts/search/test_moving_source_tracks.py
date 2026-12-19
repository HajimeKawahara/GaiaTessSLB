"""Regression tests for the moving-source nominations. No survey data needed."""
import unittest

import numpy as np

from scripts.search.moving_source_tracks import arc, candidate


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.frames = np.zeros((9, 9, 9))
        self.center = np.array([4, 4])

    def test_crossing(self):
        self.frames[np.arange(9), 4, np.arange(9)] = 20
        track = arc(self.frames, self.center)
        self.assertTrue(candidate(track))
        self.assertEqual((track['n'], track['i'], track['j']), (9, 1, 9))
        self.assertEqual((track['x'], track['y'], track['x2'], track['y2']), (0, 4, 8, 4))
        self.assertEqual((track['span'], track['offset'], track['rms']), (8, 0, 0))

    def test_track_with_empty_frame_and_outlier(self):
        self.frames[np.arange(9), np.arange(8, -1, -1), 4] = 20
        self.frames[3] = np.nan
        self.frames[7, 5, 1] = 40
        track = arc(self.frames, self.center)
        self.assertTrue(candidate(track))
        self.assertEqual((track['n'], track['y'], track['y2']), (7, 8, 0))

    def test_stationary_flare_and_missing_frames(self):
        self.frames[:, 4, 4] = [0, 0, 1, 3, 6, 3, 1, 0, 0]
        self.assertFalse(candidate(arc(self.frames, self.center)))
        self.frames[:] = np.nan
        self.assertFalse(candidate(arc(self.frames, self.center)))

    def test_far_and_short_tracks(self):
        self.frames[np.arange(9), 0, np.arange(9)] = 20
        self.assertFalse(candidate(arc(self.frames, self.center)))
        self.frames[:] = 0
        self.frames[np.arange(2, 6), 4, np.arange(2, 6)] = 20
        self.assertFalse(candidate(arc(self.frames, self.center)))


if __name__ == '__main__':
    unittest.main()
