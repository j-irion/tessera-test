"""Use March, April and May as separate training examples, with March evaluation."""
from pangaea.datasets.biomassters import BioMassters

MONTHS = (6, 7, 8)


class ThreeMonthBioMassters(BioMassters):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.multi_temporal != 1 or self.temp != 6:
            raise ValueError("Expected single-month inputs and March evaluation")

    def __len__(self):
        return len(self.id_list) * (len(MONTHS) if self.split == "train" else 1)

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if self.split == "train":
            chip_index, month_index = divmod(index, len(MONTHS))
            self.temp = MONTHS[month_index]
        else:
            chip_index = index
            self.temp = 6
        chip = self.id_list.iloc[chip_index]
        path = self.dir_features / f"{chip}_S2_{self.temp:02d}.tif"
        if not path.is_file():
            raise FileNotFoundError(f"Refusing to substitute zeros for missing image: {path}")
        return super().__getitem__(chip_index)
