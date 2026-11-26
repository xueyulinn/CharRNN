from torch.utils.data import Dataset
import glob
from rnn.utils import onehot_enc


class NameDataSet(Dataset):
    def __init__(self, dir):
        self.data = []
        self.data_tensors = []
        self.labels = []
        self.labels_tensors = []

        files = glob.glob("*.txt", root_dir=dir)
        for file in files:
            label = file.split(".")[0]
            with open(dir / file, "r") as f:
                lines = f.readlines()
                for line in lines:
                    self.data.append(line.strip())
                    self.data_tensors.append(onehot_enc(line))
                    self.labels.append(label)
                    self.labels_tensors.append(onehot_enc(label))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data = self.data[idx]
        data_tensor = self.data_tensors[idx]
        label = self.labels[idx]
        label_tensor = self.labels_tensors[idx]
        return data, data_tensor, label, label_tensor
