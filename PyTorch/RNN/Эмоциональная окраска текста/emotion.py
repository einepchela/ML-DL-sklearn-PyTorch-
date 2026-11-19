import torch
import re
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data.dataset import random_split
from collections import Counter, OrderedDict
from torch.utils.data import DataLoader

class SimpleVocab:
    def __init__(self, ordered_dict, specials=None, special_first=True):
        self.freqs = ordered_dict

        tokens = list(ordered_dict.keys())

        if specials:
            tokens = [t for t in tokens if t not in specials]
            if special_first:
                tokens = specials + tokens
            else:
                tokens = tokens + specials

        self.itos = tokens
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}
        self._default_index = None

    def __len__(self):
        return len(self.itos)

    def __getitem__(self, token):
        if token in self.stoi:
            return self.stoi[token]
        elif self._default_index is not None:
            return self._default_index
        else:
            raise RuntimeError(f"Token '{token}' not found and no default index set.")

    def __contains__(self, token):
        return token in self.stoi

    def set_default_index(self, index):
        self._default_index = index

    def insert_token(self, token, index):
        if token in self.stoi:
            raise RuntimeError(f"Token '{token}' already exists.")
        if index < 0 or index > len(self.itos):
            raise RuntimeError(f"Index {index} out of range.")
        self.itos.insert(index, token)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def lookup_token(self, index):
        return self.itos[index]

    def lookup_indices(self, tokens):
        return [self[t] for t in tokens]

class RNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, rnn_hidden_size, fc_hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.LSTM(embed_dim, rnn_hidden_size, batch_first=True)
        self.fc1 = nn.Linear(fc_hidden_size, fc_hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(fc_hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, text, length):
        out = self.embedding(text)
        out = nn.utils.rnn.pack_padded_sequence(out, length.cpu().numpy(),
                                                enforce_sorted=False, batch_first=True)
        out, (hidden, cell) = self.rnn(out)
        out = hidden[-1, :, :]
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out)

        return out

def tokenizer(text):
    text = re.sub(r'<[^>]*>', '', text)
    emoticons = re.findall(r'(?::|;|=)(?:-)?(?:\)|\(|D|P)', text.lower())
    text = (re.sub(r'[\W]+', ' ', text.lower()) + ' '.join(emoticons).replace('-', ''))
    return text.split()

def train(dataloader):
    model.train()
    total_acc, total_loss = 0, 0
    for text_batch, label_batch, length in dataloader:
        optimizer.zero_grad()
        pred = model(text_batch, length)[:, 0]
        loss = loss_fn(pred, label_batch)
        loss.backward()
        optimizer.step()
        total_acc += ((pred >= 0.5).float() == label_batch).sum().item()
        total_loss += loss.item() * label_batch.size(0)

    return total_acc / len(dataloader.dataset), total_loss / len(dataloader.dataset)

def evaluate(dataloader):
    model.eval()
    total_acc, total_loss = 0, 0
    with torch.no_grad():
        for text_batch, label_batch, length in dataloader:
            pred = model(text_batch, length)[:, 0]
            loss = loss_fn(pred, label_batch)
            total_acc += ((pred >= 0.5).float() == label_batch).sum().item()
            total_loss += loss.item() * label_batch.size(0)

    return total_acc / len(dataloader.dataset), total_loss / len(dataloader.dataset)

text_pipeline = lambda x: [vocab[token] for token in tokenizer(x)]
label_pipeline = lambda x: 1. if x == 2 else 0.

def collate_batch(batch):
    label_list, text_list, length = [], [], []
    for _label, _text in batch:
        label_list.append(label_pipeline(_label))
        processed_text = torch.tensor(text_pipeline(_text), dtype=torch.int64)
        text_list.append(processed_text)
        length.append(processed_text.size(0))
    label_list = torch.tensor(label_list)
    length = torch.tensor(length)
    padded_text_list = nn.utils.rnn.pad_sequence(text_list, batch_first=True)

    return padded_text_list, label_list, length

dataset = load_dataset("stanfordnlp/imdb")

train_list = [(label + 1, text) for label, text in zip(dataset["train"]["label"], dataset["train"]["text"])]
test_dataset  = [(label + 1, text) for label, text in zip(dataset["test"]["label"],  dataset["test"]["text"])]

torch.manual_seed(1)
train_dataset, valid_dataset = random_split(train_list, [20000, 5000])

token_counts = Counter()
for label, line in train_dataset:
    tokens = tokenizer(line)
    token_counts.update(tokens)

print('Размер словаря: ', len(token_counts))

sorted_by_freq_tuples = sorted(
    token_counts.items(), key=lambda x: x[1], reverse=True
)
ordered_dict = OrderedDict(sorted_by_freq_tuples)
vocab = SimpleVocab(ordered_dict, specials=['<pad>', '<unk>'], special_first=True)
vocab.set_default_index(vocab['<unk>'])

batch_size = 32
train_dl = DataLoader(train_dataset, batch_size=batch_size, collate_fn=collate_batch, shuffle=True)
valid_dl = DataLoader(valid_dataset, batch_size=batch_size, collate_fn=collate_batch, shuffle=False)
test_dl = DataLoader(test_dataset, batch_size=batch_size, collate_fn=collate_batch, shuffle=False)

vocab_size = len(vocab)
embed_dim = 20
rnn_hidden_size = 64
fc_hidden_size = 64

torch.manual_seed(1)
model = RNN(vocab_size, embed_dim, rnn_hidden_size, fc_hidden_size)
loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10
print('Начинаем')
for epoch in range(num_epochs):
    acc_train, loss_train = train(train_dl)
    acc_valid, loss_valid = evaluate(valid_dl)
    print(f'Эпоха {epoch} точность: {acc_train:.4f}'
          f' точность валидации: {acc_valid:.4f}')

acc_test, _ = evaluate(test_dl)
print(f'Точность при тестировании: {acc_test:.4f}')