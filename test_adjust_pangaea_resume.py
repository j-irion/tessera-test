import unittest
from adjust_pangaea_resume import corrected_epoch


class ResumeBoundaryTest(unittest.TestCase):
    def test_pre_epoch_checkpoint_resumes_next_untrained_epoch(self):
        checkpoint = {"epoch": 23, "lr_scheduler": {"last_epoch": 23 * 1632}}
        self.assertEqual(corrected_epoch(checkpoint, 6531, 4), 22)

    def test_rejects_mismatched_updates(self):
        checkpoint = {"epoch": 23, "lr_scheduler": {"last_epoch": 23 * 1632 + 1}}
        with self.assertRaises(ValueError):
            corrected_epoch(checkpoint, 6531, 4)


if __name__ == "__main__":
    unittest.main()
