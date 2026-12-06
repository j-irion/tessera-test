import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np

from terramind_imagery_pilot import find_scene


class SceneSelectionTest(unittest.TestCase):
    @patch("terramind_imagery_pilot.read_window")
    @patch("terramind_imagery_pilot.requests.get")
    def test_selects_nearest_sufficiently_clear_full_coverage(self, get, read):
        def scene(name, day):
            return {"id": name, "geometry": {"type": "Polygon", "coordinates": [[[-1,-1], [2,-1], [2,2], [-1,2], [-1,-1]]]},
                    "properties": {"datetime": f"2023-01-{day:02d}T12:00:00Z"}, "assets": {"scl": {}}}
        get.return_value.json.return_value = {"features": [scene("cloudy", 2), scene("clear", 3)], "links": []}
        read.side_effect = [np.ma.array(np.full((224, 224), 9)), np.ma.array(np.full((224, 224), 4))]
        found, valid = find_scene((0, 0, 1, 1), datetime(2023, 1, 2, 12, tzinfo=timezone.utc), "EPSG:4326", None)
        self.assertEqual(found["id"], "clear")
        self.assertTrue(valid.all())


if __name__ == "__main__":
    unittest.main()
