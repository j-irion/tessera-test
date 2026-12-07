import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np

from terramind_imagery_pilot import find_scenes, median_composite, read_window


class CompositeTest(unittest.TestCase):
    @patch("terramind_imagery_pilot.WarpedVRT")
    @patch("terramind_imagery_pilot.rasterio.open")
    @patch("terramind_imagery_pilot.rasterio.Env")
    def test_public_s3_is_read_without_credentials(self, env, source, vrt):
        vrt.return_value.__enter__.return_value.read.return_value = np.ma.array([[4]])
        result = read_window({"href": "s3://public/test.jp2"}, "EPSG:4326", None, None)
        self.assertEqual(result.item(), 4)
        self.assertEqual(env.call_args.kwargs["AWS_NO_SIGN_REQUEST"], "YES")

    def test_median_ignores_clouds_and_preserves_missing_pixels(self):
        images = [np.array([[[1, 100], [3, 10]]]), np.array([[[3, 6], [99, 20]]])]
        masks = [np.array([[True, False], [True, False]]), np.array([[True, True], [False, False]])]
        result, valid, count = median_composite(images, masks)
        np.testing.assert_equal(result[0], [[2, 6], [3, np.nan]])
        np.testing.assert_equal(valid, [[True, True], [True, False]])
        np.testing.assert_equal(count, [[2, 1], [1, 0]])
        with self.assertRaises(ValueError):
            median_composite([], [])

    @patch("terramind_imagery_pilot.requests.get")
    def test_paginates_and_sorts_by_acquisition_date(self, get):
        def scene(name, day):
            return {"id": name, "geometry": {"type": "Polygon", "coordinates": [[[-1,-1], [2,-1], [2,2], [-1,2], [-1,-1]]]},
                    "properties": {"datetime": f"2023-01-{day:02d}T12:00:00Z"}}
        page = {"features": [scene("later", 3)],
                "links": [{"rel": "next", "href": "https://earth-search.aws.element84.com/v1/search?next=1"}]}
        get.return_value.json.side_effect = [page, {"features": [scene("near", 2)], "links": []}]
        scenes = find_scenes((0, 0, 1, 1), datetime(2023, 1, 2, 12, tzinfo=timezone.utc))
        self.assertEqual([s["id"] for s in scenes], ["near", "later"])
        self.assertEqual(get.call_count, 2)


if __name__ == "__main__":
    unittest.main()
