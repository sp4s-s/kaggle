# common.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader

# ------------------------------------------------------------------
# Load & preprocess
def load_data(csv_path: str = "data.csv"):
    df = pd.read_csv(csv_path)
    # drop id column
    df = df.drop(columns=["id"])
    # fill NaN (numeric) with median, categorical with "Missing"
    cat_cols = ["Comfort_Public_Speaking"]
    num_cols = [c for c in df.columns if c not in cat_cols + ["Interaction profile"]]

    for c in cat_cols:
        df[c] = df[c].fillna("Missing")
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())

    # encode categorical
    cat_enc = {c: LabelEncoder().fit(df[c]) for c in cat_cols}
    for c, le in cat_enc.items():
        df[c] = le.transform(df[c])

    # scale numeric
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    # label encode target
    target_le = LabelEncoder().fit(df["Interaction profile"])
    df["target"] = target_le.transform(df["Interaction profile"])
    df = df.drop(columns=["Interaction profile"])

    X = df.drop(columns=["target"]).values.astype(np.float32)
    y = df["target"].values.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return (
        X_train,
        X_test,
        y_train,
        y_test,
        len(target_le.classes_),
        cat_enc,
        scaler,
        target_le,
    )

# ------------------------------------------------------------------
class TabularDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)      # (N, F)
        self.y = torch.from_numpy(y)      # (N,)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ------------------------------------------------------------------
def get_dataloaders(X_train, X_test, y_train, y_test, batch_size=64):
    train_set = TabularDataset(X_train, y_train)
    test_set  = TabularDataset(X_test,  y_test)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False)
    return train_loader, test_loader



# simple_nn.py
import torch.nn as nn
import torch.nn.functional as F

class SimpleNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, n_hidden: int = 2, n_classes: int = 2):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)



# encoder_transformer.py
import torch.nn as nn
import torch

class TabTransformer(nn.Module):
    """
    Encoder‑only transformer for tabular data.
    Each feature gets its own embedding (numeric features are projected,
    categorical features use standard embeddings). A learnable CLS token
    aggregates the record.
    """
    def __init__(
        self,
        n_numeric: int,
        cat_cardinalities: list,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dim_feedforward: int = 128,
        n_classes: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        # embeddings
        self.num_proj = nn.Linear(n_numeric, d_model)
        self.cat_embeds = nn.ModuleList(
            [nn.Embedding(card, d_model) for card in cat_cardinalities]
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        # x shape (B, F) – first numeric columns, then categorical columns
        num_part = x[:, : self.num_proj.in_features]
        cat_part = x[:, self.num_proj.in_features :]

        num_emb = self.num_proj(num_part).unsqueeze(1)          # (B,1,D)
        cat_emb = [emb(cat_part[:, i].long()).unsqueeze(1) for i, emb in enumerate(self.cat_embeds)]
        cat_emb = torch.cat(cat_emb, dim=1)                     # (B, C, D)

        seq = torch.cat([self.cls_token.expand(x.size(0), -1, -1), num_emb, cat_emb], dim=1)
        enc_out = self.encoder(seq)                            # (B, L, D)
        cls_out = enc_out[:, 0, :]                             # (B, D)
        logits = self.head(cls_out)
        return logits


# decoder_transformer.py
import torch.nn as nn
import torch

class DecoderOnlyTransformer(nn.Module):
    """
    Treat the record as a token sequence and autoregressively predict the label token.
    """
    def __init__(
        self,
        vocab_size: int,          # number of distinct token values (incl. CLS)
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dim_feedforward: int = 128,
        n_classes: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 512, d_model))  # max seq length

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, n_classes)

        self.start_token = nn.Parameter(torch.randn(1, 1, d_model))

    def forward(self, x):
        # x shape (B, F) – integer token ids (already encoded)
        seq = self.tok_emb(x.long()) + self.pos_emb[:, :x.size(1), :]
        # prepend start token
        seq = torch.cat([self.start_token.expand(x.size(0), -1, -1), seq], dim=1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(seq.size(1)).to(seq.device)
        dec_out = self.decoder(seq, memory=None, tgt_mask=tgt_mask)
        logits = self.head(dec_out[:, -1, :])      # use last token (label position)
        return logits




# full_transformer.py
import torch.nn as nn
import torch

class EncoderDecoderTransformer(nn.Module):
    """
    Classic seq2seq transformer where the source is the feature sequence
    and the target is a single label token.
    """
    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dim_feedforward: int = 128,
        n_classes: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.src_emb = nn.Embedding(src_vocab, d_model)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 512, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, n_classes)

        self.start_token = nn.Parameter(torch.randn(1, 1, d_model))

    def forward(self, src):
        src_seq = self.src_emb(src.long()) + self.pos_emb[:, :src.size(1), :]
        mem = self.encoder(src_seq)

        tgt = self.start_token.expand(src.size(0), -1, -1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1)).to(tgt.device)
        dec_out = self.decoder(tgt, mem, tgt_mask=tgt_mask)
        logits = self.head(dec_out[:, -1, :])
        return logits



# train.py
import wandb
import torch
import torch.nn as nn
import torch.optim as optim
from torchmetrics import Accuracy
from common import load_data, get_dataloaders
from simple_nn import SimpleNN
from encoder_transformer import TabTransformer
from decoder_transformer import DecoderOnlyTransformer
from full_transformer import EncoderDecoderTransformer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
torch.manual_seed(SEED)

# ------------------------------------------------------------------
def build_model(model_type: str, input_dim: int, n_classes: int, cat_card: list):
    if model_type == "mlp":
        return SimpleNN(input_dim, hidden_dim=64, n_hidden=2, n_classes=n_classes).to(DEVICE)
    if model_type == "encoder":
        # first part numeric, rest categorical
        n_num = input_dim - len(cat_card)
        return TabTransformer(
            n_numeric=n_num,
            cat_cardinalities=cat_card,
            d_model=64,
            n_heads=4,
            n_layers=2,
            dim_feedforward=128,
            n_classes=n_classes,
        ).to(DEVICE)
    if model_type == "decoder":
        vocab = int(input_dim) + 1          # simple integer tokens
        return DecoderOnlyTransformer(vocab, d_model=64, n_heads=4, n_layers=2,
                                      dim_feedforward=128, n_classes=n_classes).to(DEVICE)
    if model_type == "full":
        vocab = int(input_dim) + 1
        return EncoderDecoderTransformer(vocab, vocab, d_model=64, n_heads=4,
                                         n_layers=2, dim_feedforward=128,
                                         n_classes=n_classes).to(DEVICE)
    raise ValueError(f"unknown model_type {model_type}")

# ------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, acc_metric):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        acc_metric.update(logits.softmax(dim=-1), y)
    return total_loss / len(loader.dataset), acc_metric.compute().item()

def evaluate(model, loader, criterion, acc_metric):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            acc_metric.update(logits.softmax(dim=-1), y)
    return total_loss / len(loader.dataset), acc_metric.compute().item()

# ------------------------------------------------------------------
def main(model_type: str = "encoder", epochs: int = 30, batch_size: int = 64):
    wandb.init(project="interaction-profile", config=dict(
        model_type=model_type,
        epochs=epochs,
        batch_size=batch_size,
        seed=SEED,
    ))
    X_train, X_test, y_train, y_test, n_classes, cat_enc, scaler, target_le = load_data()
    train_loader, test_loader = get_dataloaders(X_train, X_test, y_train, y_test, batch_size)

    # numeric vs categorical split info for the encoder model
    cat_card = [len(le.classes_) for le in cat_enc.values()]

    model = build_model(model_type, X_train.shape[1], n_classes, cat_card)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    train_acc = Accuracy(task="multiclass", num_classes=n_classes).to(DEVICE)
    val_acc   = Accuracy(task="multiclass", num_classes=n_classes).to(DEVICE)

    for epoch in range(1, epochs + 1):
        train_loss, train_auc = train_one_epoch(model, train_loader, criterion, optimizer, train_acc)
        val_loss,   val_auc   = evaluate(model, test_loader, criterion, val_acc)

        wandb.log(
            {
                "epoch": epoch,
                "train/loss": train_loss,
                "train/acc": train_auc,
                "val/loss":   val_loss,
                "val/acc":    val_auc,
            }
        )
        # reset metrics
        train_acc.reset()
        val_acc.reset()

    # final test evaluation
    test_loss, test_acc = evaluate(model, test_loader, criterion, Accuracy(task="multiclass", num_classes=n_classes).to(DEVICE))
    wandb.log({"test/loss": test_loss, "test/acc": test_acc})
    wandb.finish()

if __name__ == "__main__":
    # change model_type to "mlp", "encoder", "decoder", "full"
    main(model_type="encoder")
    