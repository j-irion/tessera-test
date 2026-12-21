import unittest

from run_biomassters_3month_50pct import validate_halves


class Spring50Test(unittest.TestCase):
    def test_halves_partition_training_chips(self):
        validate_halves(list("abcde"), list("ab"), list("cde"))
        with self.assertRaises(ValueError): validate_halves(list("abcde"), list("abc"), list("cde"))
        with self.assertRaises(ValueError): validate_halves(list("abcde"), list("ab"), list("cd"))
        with self.assertRaises(ValueError): validate_halves(list("abcde"), list("aa"), list("cde"))


if __name__ == "__main__":
    unittest.main()
