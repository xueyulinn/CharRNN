import torch
from rnn import data
from pathlib import Path

device = "cpu"

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"

NAME_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "names"


def main():
    alldata = data.NameDataSet(NAME_DIR)
    print(f"loaded {len(alldata)} items of data")
    print(f"example = {alldata[0]}")


if __name__ == "__main__":
    print(device)
    main()
