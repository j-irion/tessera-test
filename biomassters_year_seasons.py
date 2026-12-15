"""Available monthly BioMassters images as independent examples, optionally by season."""
from pangaea.datasets.biomassters import BioMassters

SEASONS = {"winter": (3, 4, 5), "spring": (6, 7, 8), "summer": (9, 10, 11), "autumn": (0, 1, 2)}


class AnnualBioMassters(BioMassters):
    def __init__(self, *args, months=None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.multi_temporal != 1:
            raise ValueError("Annual examples must contain one month at a time")
        self.months = tuple(range(12)) if months is None else tuple(months)
        if not self.months or len(set(self.months)) != len(self.months) or any(m not in range(12) for m in self.months):
            raise ValueError("Invalid month selection")
        self.observations = [(i, month) for i, chip in enumerate(self.id_list) for month in self.months
                             if (self.dir_features / f"{chip}_S2_{month:02d}.tif").is_file()]
        if not self.observations:
            raise ValueError(f"No monthly images for split {self.split}")

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, index):
        if index < 0 or index >= len(self.observations): raise IndexError(index)
        chip_index, month = self.observations[index]
        chip = self.id_list.iloc[chip_index]
        path = self.dir_features / f"{chip}_S2_{month:02d}.tif"
        if not path.is_file(): raise FileNotFoundError(f"Missing image; refusing zero substitution: {path}")
        self.temp = month
        return super().__getitem__(chip_index)
