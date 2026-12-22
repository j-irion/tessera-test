import copy
import unittest

from hpc.verify_annual_protocol import verify_ready


class AnnualProtocolTest(unittest.TestCase):
    def test_requires_matching_splits_observations_and_statistics(self):
        ready = {"splits": {"train": 2}, "training_observation_sha256": "abc", "year_months": [0, 1],
                 "seasons": {"winter": [0]}, "statistics": {"mean": [2., 3.], "std": [1., 4.], "pixels": 123}}
        verify_ready(copy.deepcopy(ready), ready)
        for mutate in (lambda x: x["splits"].update(train=3),
                       lambda x: x.update(training_observation_sha256="different"),
                       lambda x: x["statistics"]["mean"].__setitem__(0, 5.),
                       lambda x: x["statistics"]["std"].append(2.),
                       lambda x: x["statistics"].update(pixels=124)):
            changed = copy.deepcopy(ready); mutate(changed)
            with self.assertRaises(ValueError): verify_ready(changed, ready)


if __name__ == "__main__": unittest.main()
