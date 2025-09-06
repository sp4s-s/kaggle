
#!/usr/bin/env python3
import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split

# -----------------------------
# Utilities
# -----------------------------

def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    # \"\"\"Unify headers: strip, lowercase-esque via underscores, and hyphens to underscores.\"\"\"
    df = df.copy()
    df.columns = [c.strip().replace(' ', '_').replace('-', '_') for c in df.columns]
    return df


def infer_types(df: pd.DataFrame, target_col: str = None) -> Tuple[List[str], List[str]]:
    # \"\"\"
    Return (categorical_cols, continuous_cols).
    Categorical = object dtype or low-cardinality strings or yes/no-like entries.
    Continuous = numeric (int/float) except id and target.
    # \"\"\"
    cat_cols, cont_cols = [], []
    for c in df.columns:
        if c == target_col or c.lower() == 'id':
            continue
        s = df[c]
        if s.dtype == "O":
            cat_cols.append(c)
            continue
        if pd.api.types.is_integer_dtype(s) or pd.api.types.is_float_dtype(s):
            # Detect boolean-like numeric
            unique_vals = pd.unique(s.dropna())
            if len(unique_vals) <= 2:
                cat_cols.append(c)
            else:
                cont_cols.append(c)
        else:
            cat_cols.append(c)
    return cat_cols, cont_cols


def build_category_maps(df: pd.DataFrame, cat_cols: List[str]) -> Dict[str, Dict[str, int]]:
    # \"\"\"Map each categorical column's categories to integer IDs, reserving 0 for UNK.\"\"\"
    maps = {}
    for c in cat_cols:
        vals = df[c].astype("string").fillna("<NA>").str.strip()
        cats = pd.Categorical(vals).categories.tolist()
        maps[c] = {cat: i + 1 for i, cat in enumerate(cats)}  # 0 reserved for unknown
    return maps


def numerical_stats(df: pd.DataFrame, cont_cols: List[str]) -> Dict[str, Tuple[float, float]]:
    stats = {}
    for c in cont_cols:
        col = pd.to_numeric(df[c], errors="coerce")
        mean = float(col.mean()) if np.isfinite(col.mean()) else 0.0
        std = float(col.std(ddof=0)) if np.isfinite(col.std(ddof=0)) and float(col.std(ddof=0)) > 0 else 1.0
        stats[c] = (mean, std)
    return stats


def encode_frame(
    df: pd.DataFrame,
    cat_cols: List[str],
    cont_cols: List[str],
    cat_maps: Dict[str, Dict[str, int]],
    cont_stats: Dict[str, Tuple[float, float]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    # categorical
    cat_arrays = []
    for c in cat_cols:
        vals = df[c].astype("string").fillna("<NA>").str.strip()
        mapping = cat_maps[c]
        ids = vals.map(lambda v: mapping.get(v, 0)).astype(np.int64).to_numpy()
        cat_arrays.append(ids.reshape(-1, 1))
    X_cat = np.concatenate(cat_arrays, axis=1) if cat_arrays else np.zeros((len(df), 0), dtype=np.int64)

    # continuous
    cont_arrays = []
    for c in cont_cols:
        mean, std = cont_stats[c]
        col = pd.to_numeric(df[c], errors="coerce").fillna(mean)
        col = ((col - mean) / std).astype(np.float32).to_numpy().reshape(-1, 1)
        cont_arrays.append(col)
    X_cont = np.concatenate(cont_arrays, axis=1) if cont_arrays else np.zeros((len(df), 0), dtype=np.float32)

    return torch.tensor(X_cat, dtype=torch.long), torch.tensor(X_cont, dtype=torch.float32)


class TabularDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        target_col: str,
        cat_cols: List[str],
        cont_cols: List[str],
        cat_maps: Dict[str, Dict[str, int]],
        cont_stats: Dict[str, Tuple[float, float]],
        label_map: Dict[str, int],
    ):
        self.df = df.reset_index(drop=True).copy()
        self.target_col = target_col
        self.cat_cols = cat_cols
        self.cont_cols = cont_cols
        self.cat_maps = cat_maps
        self.cont_stats = cont_stats
        self.label_map = label_map

        self.X_cat, self.X_cont = encode_frame(self.df, self.cat_cols, self.cont_cols, self.cat_maps, self.cont_stats)
        y_vals = self.df[target_col].astype("string").str.strip()
        self.y = torch.tensor([self.label_map[v] for v in y_vals], dtype=torch.long)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return self.X_cat[idx], self.X_cont[idx], self.y[idx]


class TabularModel(nn.Module):
    def __init__(self, cat_cardinalities: List[int], cont_dim: int, out_dim: int, hidden_dims: List[int] = None, p: float = 0.1):
        super().__init__()
        self.embeddings = nn.ModuleList()
        emb_dims = []
        for card in cat_cardinalities:
            dim = min(50, max(4, int(round(1.6 * (card ** 0.56)))))
            self.embeddings.append(nn.Embedding(card, dim))
            emb_dims.append(dim)
        self.emb_out_dim = sum(emb_dims)
        self.cont_dim = cont_dim

        input_dim = self.emb_out_dim + cont_dim
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        layers = []
        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(dims[i + 1]))
            layers.append(nn.Dropout(p))
        layers.append(nn.Linear(dims[-1], out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_cat: torch.Tensor, x_cont: torch.Tensor):
        embs = []
        for i, emb in enumerate(self.embeddings):
            embs.append(emb(x_cat[:, i]))
        emb_cat = torch.cat(embs, dim=1) if len(embs) else torch.zeros(x_cont.size(0), 0, device=x_cont.device)
        x = torch.cat([emb_cat, x_cont], dim=1) if self.cont_dim or self.embeddings else emb_cat
        logits = self.mlp(x)
        return logits


def early_stopping_train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 50,
    lr: float = 3e-4,
    weight_decay: float = 1e-5,
    patience: int = 8,
    label_smoothing: float = 0.0,
):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    best_state = None
    best_val = float("inf")
    patience_left = patience

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb_cat, xb_cont, yb in train_loader:
            xb_cat = xb_cat.to(device)
            xb_cont = xb_cont.to(device)
            yb = yb.to(device)

            opt.zero_grad()
            logits = model(xb_cat, xb_cont)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item() * yb.size(0)

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for xb_cat, xb_cont, yb in val_loader:
                xb_cat = xb_cat.to(device)
                xb_cont = xb_cont.to(device)
                yb = yb.to(device)
                logits = model(xb_cat, xb_cont)
                loss = criterion(logits, yb)
                val_loss += loss.item() * yb.size(0)
                pred = logits.argmax(dim=1)
                correct += (pred == yb).sum().item()
                total += yb.size(0)

        train_loss = total_loss / len(train_loader.dataset)
        val_loss = val_loss / len(val_loader.dataset)
        val_acc = correct / max(1, total)

        print(f\"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}\")

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(\"Early stopping.\")
                break

    if best_state is not None:
        model.load_state_dict(best_state)


def train_main(args):
    set_seed(args.seed)
    device = torch.device(\"cuda\" if torch.cuda.is_available() and not args.cpu else \"cpu\")

    train_path = Path(args.train_csv)
    assert train_path.exists(), f\"Train CSV not found: {train_path}\"
    df = pd.read_csv(train_path)

    df = normalize_cols(df)
    target_candidates = [c for c in df.columns if c.lower().replace('_','') == 'interactionprofile']
    if not target_candidates:
        raise ValueError(\"Could not find target column. Expected something like 'Interaction profile' or 'Interaction_profile'.\")
    target_col = target_candidates[0]

    for c in df.columns:
        if c == target_col:
            continue
        if df[c].dtype == \"O\":
            df[c] = df[c].astype(\"string\").str.strip()

    cat_cols, cont_cols = infer_types(df, target_col=target_col)
    cat_maps = build_category_maps(df, cat_cols)
    cont_stats = numerical_stats(df, cont_cols)

    labels = pd.Categorical(df[target_col].astype(\"string\").str.strip()).categories.tolist()
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    idx_to_label = {i: lab for lab, i in label_to_idx.items()}

    full_ds = TabularDataset(df, target_col, cat_cols, cont_cols, cat_maps, cont_stats, label_to_idx)

    n_total = len(full_ds)
    n_val = max(int(n_total * args.val_ratio), 1) if n_total > 1 else 0
    n_train = n_total - n_val
    if n_val > 0:
        train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))
    else:
        train_ds, val_ds = full_ds, full_ds

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    cat_cardinalities = []
    for c in cat_cols:
        card = max(cat_maps[c].values(), default=0) + 1  # +1 for UNK at 0
        cat_cardinalities.append(card)
    cont_dim = len(cont_cols)
    out_dim = len(labels)
    model = TabularModel(cat_cardinalities, cont_dim, out_dim, hidden_dims=args.hidden_dims, p=args.dropout).to(device)

    early_stopping_train(
        model,
        train_loader,
        val_loader,
        device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        label_smoothing=args.label_smoothing,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        \"cat_cols\": cat_cols,
        \"cont_cols\": cont_cols,
        \"cat_maps\": cat_maps,
        \"cont_stats\": cont_stats,
        \"label_to_idx\": label_to_idx,
        \"idx_to_label\": idx_to_label,
        \"cat_cardinalities\": cat_cardinalities,
        \"cont_dim\": cont_dim,
        \"out_dim\": out_dim,
        \"model_state_dict\": model.state_dict(),
        \"hidden_dims\": args.hidden_dims,
        \"dropout\": args.dropout,
    }
    torch.save(bundle, out_dir / \"model_bundle.pt\")


    meta = {
        \"target_col\": target_col,
        \"normalized_headers\": True,
        \"val_ratio\": args.val_ratio,
        \"epochs\": args.epochs,
        \"batch_size\": args.batch_size,
        \"lr\": args.lr,
        \"weight_decay\": args.weight_decay,
        \"patience\": args.patience,
        \"label_smoothing\": args.label_smoothing,
        \"device\": str(device),
    }
    with open(out_dir / \"meta.json\", \"w\") as f:
        json.dump(meta, f, indent=2)

    print(f\"Saved model bundle to: {out_dir / 'model_bundle.pt'}\")
    print(f\"Label mapping: {label_to_idx}\")


def infer_main(args):
    device = torch.device(\"cuda\" if torch.cuda.is_available() and not args.cpu else \"cpu\")
    model_dir = Path(args.model_dir)
    bundle_path = model_dir / \"model_bundle.pt\"
    assert bundle_path.exists(), f\"Model bundle not found at {bundle_path}\"
    bundle = torch.load(bundle_path, map_location=\"cpu\")


    test_path = Path(args.test_csv)
    assert test_path.exists(), f\"Test CSV not found: {test_path}\"
    df_test = pd.read_csv(test_path)
    df_test = normalize_cols(df_test)

    cat_cols = bundle[\"cat_cols\"]
    cont_cols = bundle[\"cont_cols\"]
    cat_maps = bundle[\"cat_maps\"]
    cont_stats = bundle[\"cont_stats\"]
    idx_to_label = bundle[\"idx_to_label\"]
    hidden_dims = bundle[\"hidden_dims\"]
    dropout = bundle[\"dropout\"]

    X_cat, X_cont = encode_frame(df_test, cat_cols, cont_cols, cat_maps, cont_stats)

    cat_cardinalities = bundle[\"cat_cardinalities\"]
    cont_dim = bundle[\"cont_dim\"]
    out_dim = bundle[\"out_dim\"]
    model = TabularModel(cat_cardinalities, cont_dim, out_dim, hidden_dims=hidden_dims, p=dropout).to(device)
    model.load_state_dict(bundle[\"model_state_dict\"])
    model.eval()

    preds = []
    with torch.no_grad():
        for i in range(0, len(df_test), args.batch_size):
            xb_cat = X_cat[i : i + args.batch_size].to(device)
            xb_cont = X_cont[i : i + args.batch_size].to(device)
            logits = model(xb_cat, xb_cont)
            pred_idx = logits.argmax(dim=1).cpu().numpy().tolist()
            preds.extend(pred_idx)

    labels = [idx_to_label[int(i)] for i in preds]

    id_col_candidates = [c for c in df_test.columns if c.lower() == \"id\"]
    if id_col_candidates:
        id_col = id_col_candidates[0]
        out_df = pd.DataFrame({\"id\": df_test[id_col].values, \"Interaction_profile\": labels})
    else:
        out_df = pd.DataFrame({\"Interaction_profile\": labels})

    out_path = Path(args.out_csv)
    out_df.to_csv(out_path, index=False)
    print(f\"Wrote predictions to: {out_path}\")


def build_argparser():
    p = argparse.ArgumentParser(description=\"TFUG Bhubaneswar | Tabular Torch Pipeline (classification)\")
    sub = p.add_subparsers(dest=\"cmd\", required=True)

    pt = sub.add_parser(\"train\", help=\"Train a tabular classifier\")
    pt.add_argument(\"--train_csv\", type=str, required=True, help=\"Path to train.csv\")
    pt.add_argument(\"--out_dir\", type=str, default=\"./model\", help=\"Directory to save model\")
    pt.add_argument(\"--epochs\", type=int, default=50)
    pt.add_argument(\"--batch_size\", type=int, default=512)
    pt.add_argument(\"--lr\", type=float, default=3e-4)
    pt.add_argument(\"--weight_decay\", type=float, default=1e-5)
    pt.add_argument(\"--patience\", type=int, default=8)
    pt.add_argument(\"--label_smoothing\", type=float, default=0.0)
    pt.add_argument(\"--val_ratio\", type=float, default=0.15)
    pt.add_argument(\"--seed\", type=int, default=42)
    pt.add_argument(\"--cpu\", action=\"store_true\", help=\"Force CPU\")
    pt.add_argument(\"--dropout\", type=float, default=0.15)
    pt.add_argument(\"--hidden_dims\", type=int, nargs=\"+\", default=[256, 128, 64])

    pi = sub.add_parser(\"infer\", help=\"Run inference on test.csv and write submission\")
    pi.add_argument(\"--test_csv\", type=str, required=True, help=\"Path to test.csv\")
    pi.add_argument(\"--model_dir\", type=str, required=True, help=\"Directory containing model_bundle.pt\")
    pi.add_argument(\"--out_csv\", type=str, required=True, help=\"Path to write predictions CSV\")
    pi.add_argument(\"--batch_size\", type=int, default=1024)
    pi.add_argument(\"--cpu\", action=\"store_true\", help=\"Force CPU\")

    return p


def main():
    parser = build_argparser()
    args = parser.parse_args()
    if args.cmd == \"train\":
        train_main(args)
    elif args.cmd == \"infer\":
        infer_main(args)
    else:
        raise ValueError(\"Unknown command\")


if __name__ == "__main__":
    main()
