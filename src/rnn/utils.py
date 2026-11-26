import string
import torch
import unicodedata
# We can use "_" to represent an out-of-vocabulary character, that is, any character we are not handling in our model
allowed_characters = string.ascii_letters + " .,;'" + "_"
n_letters = len(allowed_characters)


def uni_to_asci(s):
    return "".join(c for c in unicodedata.normalize('NFD', s)
                   if unicodedata.category(c) != 'Mn'
                   and c in allowed_characters)


def onehot_enc(line):
    def word_to_idx(word):
        idx = allowed_characters.find(word)
        return idx if idx > -1 else allowed_characters.find("_")
    enc = torch.zeros((len(line), 1, n_letters))
    for idx, word in enumerate(line):
        enc[idx, 0, word_to_idx(word)] = 1
    return enc
