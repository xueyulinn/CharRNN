import glob
from pathlib import Path


def test_read_files():
    dir_path = Path(__file__).resolve().parent.parent / "data" / "names"
    text_files = glob.glob("*.txt", root_dir=dir_path, recursive=True)
    for file in text_files:
        print(file.split()[0])
        with open(dir_path / file, "r") as f:
            lines = f.readlines()
        for line in lines:
            print(line.strip())
        break
