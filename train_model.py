import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import time
import random
from torch.utils.data import Dataset, DataLoader
import config as Config
from model_core import AlphaStrategist

# ---REPRODUCIBILITY & SETUP---

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def print_data_profile(split):
    """
    Prints a summary of the Class Distribution and Average Oracle Returns.
    """
    y_path = os.path.join(Config.PROCESSED_DIR, f"{split}_y.npy")
    p_path = os.path.join(Config.PROCESSED_DIR, f"{split}_payoffs.npy")

    if not os.path.exists(y_path):
        print(f"[{split.upper()}] Data not found.")
        return

    y = np.load(y_path)
    p = np.load(p_path)

    total = len(y)
    print(f"\n[{split.upper()} SET PROFILE] Total Samples: {total:,}")
    print(f"{'Class':<10} | {'Count':<8} | {'Mix %':<8} | {'Avg Oracle Ret':<15}")
    print("-" * 50)

    classes = {0: 'SHORT', 1: 'HOLD', 2: 'LONG'}

    for cls_idx in [0, 1, 2]:
        mask = (y == cls_idx)
        count = mask.sum()
        pct = count / total if total > 0 else 0

        if count > 0:
            avg_ret = p[mask, cls_idx].mean()
        else:
            avg_ret = 0.0

        cls_name = classes.get(cls_idx, "UNKNOWN")
        print(f"{cls_name:<10} | {count:<8,} | {pct:<8.1%} | {avg_ret:+.4%}")
    print("-" * 50)

# ---DATASET PREP------

class StockDataset(Dataset):
    def __init__(self, split='train'):
        x_path = os.path.join(Config.PROCESSED_DIR, f"{split}_X.npy")
        s_path = os.path.join(Config.PROCESSED_DIR, f"{split}_sector.npy")
        p_path = os.path.join(Config.PROCESSED_DIR, f"{split}_payoffs.npy")
        y_path = os.path.join(Config.PROCESSED_DIR, f"{split}_y.npy")
        adj_p_path = os.path.join(Config.PROCESSED_DIR, f"{split}_adj_payoffs.npy")

        if not os.path.exists(x_path):
            raise FileNotFoundError(f"Data not found at {x_path}")

        print(f"Loading {split} data to CPU Memory...")
        self.X = torch.from_numpy(np.load(x_path)).float()
        self.s = torch.from_numpy(np.load(s_path)).long()
        self.p = torch.from_numpy(np.load(p_path)).float()
        self.y = torch.from_numpy(np.load(y_path)).long()
        self.adj_p = torch.from_numpy(np.load(adj_p_path)).float()

    def __len__(self): return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.s[idx], self.p[idx], self.y[idx], self.adj_p[idx]


# ---TRAINING LOOP---
def _run_train_epoch(model, loader, optimizer, criterion, epoch_idx):
    model.train()

    total_loss = 0
    total_correct = 0
    total_samples = 0
    total_pnl = 0.0

    num_batches = len(loader)
    log_interval = max(1, num_batches // 4)

    start_time = time.time()

    for batch_idx, (X, s, p, y, adj_p) in enumerate(loader):
        X, s = X.to(Config.DEVICE, non_blocking=True), s.to(Config.DEVICE, non_blocking=True)
        p, y = p.to(Config.DEVICE, non_blocking=True), y.to(Config.DEVICE, non_blocking=True)
        adj_p = adj_p.to(Config.DEVICE, non_blocking=True)

        optimizer.zero_grad()

        # Forward
        logits = model(X, s)
        raw_losses = criterion(logits, y)

        # --- WEIGHTING LOGIC ---
        # Profit Weight = return for Y
        batch_indices = torch.arange(y.size(0), device=y.device)
        profit_weights = adj_p[batch_indices, y]

        # 2. Scarcity Weight: Balance the classes
        class_counts = torch.bincount(y, minlength=3).float()
        inv_freq = 1.0 / (class_counts + 1e-6)
        norm_class_weights = inv_freq / inv_freq.mean()
        sample_balance_weights = norm_class_weights[y]

        # 3. Combine
        # We multiply Profit * Scarcity.
        # We clip to 10.0 to prevent exploding gradients.
        final_weights = profit_weights * sample_balance_weights
        final_weights = torch.clamp(final_weights, max=10.0)

        # ---LOSS ---
        # Weighted Mean
        loss = (raw_losses * final_weights).sum() / (final_weights.sum() + 1e-8)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # --- METRICS ---
        preds = torch.argmax(logits, dim=1)

        # PnL Calculation
        chosen_payoffs = p[batch_indices, preds]
        batch_pnl = chosen_payoffs.sum().item()

        total_loss += loss.item()
        total_correct += (preds == y).sum().item()
        total_pnl += batch_pnl
        total_samples += y.size(0)

        # Logging
        if (batch_idx + 1) % log_interval == 0:
            curr_loss = total_loss / (batch_idx + 1)
            curr_acc = total_correct / total_samples
            curr_pnl = total_pnl / total_samples

            non_hold_mask = (preds != 1)
            act_rate = non_hold_mask.float().mean().item()

            if non_hold_mask.sum() > 0:
                trade_pnls = chosen_payoffs[non_hold_mask]
                win_rate = (trade_pnls > 0).float().mean().item()
            else:
                win_rate = 0.0

            progress = ((batch_idx + 1) / num_batches) * 100
            print(f"  [Ep {epoch_idx + 1} | {progress:.0f}%] "
                  f"Loss: {curr_loss:.4f} | Acc: {curr_acc:.2%} | "
                  f"PnL: {curr_pnl:+.4%} | Act: {act_rate:.1%} | Win: {win_rate:.1%}")

    duration = time.time() - start_time
    samples_per_sec = total_samples / duration if duration > 0 else 0

    return total_loss / len(loader), total_correct / total_samples, samples_per_sec

# ---VALIDATION ---
def _run_validation(model, loader):
    model.eval()
    correct = 0
    total = 0
    total_realized_pnl = 0.0
    total_actions = 0
    total_wins = 0

    with torch.no_grad():
        for X, s, p, y, _ in loader:
            X, s = X.to(Config.DEVICE, non_blocking=True), s.to(Config.DEVICE, non_blocking=True)
            p, y = p.to(Config.DEVICE, non_blocking=True), y.to(Config.DEVICE, non_blocking=True)

            logits = model(X, s)
            preds = torch.argmax(logits, dim=1)

            correct += (preds == y).sum().item()
            total += y.size(0)

            batch_indices = torch.arange(y.size(0), device=y.device)
            chosen_payoffs = p[batch_indices, preds]

            total_realized_pnl += chosen_payoffs.sum().item()

            non_hold_mask = (preds != 1)
            total_actions += non_hold_mask.sum().item()

            if non_hold_mask.sum() > 0:
                trades = chosen_payoffs[non_hold_mask]
                total_wins += (trades > 0).sum().item()

    acc = correct / total
    avg_pnl = total_realized_pnl / total
    act_rate = total_actions / total if total > 0 else 0.0
    win_rate = total_wins / total_actions if total_actions > 0 else 0.0

    return acc, avg_pnl, act_rate, win_rate


# ---MAIN BODY---

def train_model(model_idx=0, seed=42):
    set_seed(seed)
    print(f"\n=== Training Alpha Strategist (Decoupled Architecture) ===")
    print(f"Config: Hurdle Rate {Config.MIN_PROFIT:.2%} (Cost of Holding)")

    print_data_profile('train')
    print_data_profile('val')

    loader_args = {
        'batch_size': Config.BATCH_SIZE,
        'num_workers': 2,
        'pin_memory': True,
        'persistent_workers': True
    }

    train_ds = StockDataset(split='train')
    val_ds = StockDataset(split='val')

    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)

    model = AlphaStrategist().to(Config.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)

    criterion = nn.CrossEntropyLoss(reduction='none', label_smoothing=Config.LABEL_SMOOTHING)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )

    # create directory to save model
    if not os.path.exists(Config.MODEL_PATH):
        os.makedirs(Config.MODEL_PATH)

    checkpoint_path = os.path.join(Config.MODEL_PATH, f"model_{model_idx}.pth")
    best_val_pnl = -float('inf')

    for epoch in range(Config.EPOCHS):
        _, _, speed = _run_train_epoch(model, train_loader, optimizer, criterion, epoch)
        val_acc, val_pnl, val_act, val_win = _run_validation(model, val_loader)

        scheduler.step(val_pnl)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch {epoch + 1:02d} Summary | Speed: {int(speed)}/s | "
              f"Val Acc: {val_acc:.2%} | Val PnL: {val_pnl:+.4%} | "
              f"Act: {val_act:.1%} | Win: {val_win:.1%} | LR: {current_lr:.1e}")
        print("-" * 65)

        # save checkpoints
        if val_pnl > best_val_pnl:
            best_val_pnl = val_pnl
            print(f"  >>> New Best PnL ({best_val_pnl:+.4%})! Saving...")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_val_pnl': best_val_pnl
            }, checkpoint_path)


if __name__ == "__main__":
    train_model(model_idx=0, seed=42)