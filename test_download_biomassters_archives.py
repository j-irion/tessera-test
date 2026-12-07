import unittest
from download_biomassters_archives import NAMES, select_files


class ArchiveManifestTest(unittest.TestCase):
    def test_selects_all_archives_with_hashes(self):
        entries = [{"path": n, "size": 12, "lfs": {"size": 12, "oid": "a" * 64}} for n in NAMES]
        entries.append({"path": "unused", "size": 0})
        selected = select_files(entries)
        self.assertEqual([x["name"] for x in selected], NAMES)
        self.assertTrue(all(x["sha256"] == "a" * 64 for x in selected))
        entries[0]["lfs"]["size"] = 13
        with self.assertRaises(ValueError):
            select_files(entries)


if __name__ == "__main__":
    unittest.main()
