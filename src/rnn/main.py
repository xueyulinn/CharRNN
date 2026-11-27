import torch
from rnn import data, model, engine
from pathlib import Path
import torch.nn as nn

device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"

NAME_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "names"


def main():
    alldata = data.NameDataSet(NAME_DIR)
    g = torch.Generator(device="cpu").manual_seed(2024)
    train_data, test_data = torch.utils.data.random_split(
        alldata, [.85, .15], generator=g)

    n_hidden = 128
    n_letters = 58
    rnn = model.CharRNN(n_letters, n_hidden, len(alldata.labels_uniq))

    loss_fn = nn.NLLLoss()
    optimizer = torch.optim.SGD(rnn.parameters(), lr=1e-3)
    epochs = 27
    all_loss = []
    for _ in range(epochs):
        loss = engine.train(train_data, 64, rnn, loss_fn, optimizer)
        all_loss.append(loss)

    # plt.figure()
    # plt.plot(all_loss)
    # plt.show()

    engine.evaluate(rnn, test_data, classes=alldata.labels_uniq)


if __name__ == "__main__":
    print(device)
    main()
