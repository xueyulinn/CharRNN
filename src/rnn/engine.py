import numpy as np
import random
import matplotlib.pylab as plt
import matplotlib.ticker as ticker
import torch


def train(dataset, batch_size, model, loss_fn, optimizer):
    model.train()
    total_loss = 0.0
    size = len(dataset)
    batches = list(range(size))  # all indices
    random.shuffle(batches)

    batches = np.array_split(batches, size // batch_size)
    for batch in batches:
        for i in batch:
            _, data_tensor, _, label_tensor = dataset[i]
            pred = model(data_tensor)
            loss = loss_fn(pred, label_tensor)
            total_loss += loss.item()
            loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    return total_loss / size


def label_from_output(output, output_labels):
    top_n, top_i = output.topk(1)
    label_i = top_i[0].item()
    return output_labels[label_i], label_i


def evaluate(rnn, dataset, classes):
    confusion = torch.zeros(len(classes), len(classes))

    rnn.eval()  # set to eval mode
    with torch.no_grad():
        for i in range(len(dataset)):
            _, data_tensor, label, label_tensor = dataset[i]
            output = rnn(data_tensor)
            guess, guess_i = label_from_output(output, classes)
            label_i = classes.index(label)
            confusion[label_i][guess_i] += 1

    # Normalize by dividing every row by its sum
    for i in range(len(classes)):
        denom = confusion[i].sum()
        if denom > 0:
            confusion[i] = confusion[i] / denom

    # Set up plot
    fig = plt.figure()
    ax = fig.add_subplot(111)
    # numpy uses cpu here so we need to use a cpu version
    cax = ax.matshow(confusion.cpu().numpy())
    fig.colorbar(cax)

    # Set up axes
    ax.set_xticks(np.arange(len(classes)), labels=classes, rotation=90)
    ax.set_yticks(np.arange(len(classes)), labels=classes)

    # Force label at every tick
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(1))

    # sphinx_gallery_thumbnail_number = 2
    plt.show()
