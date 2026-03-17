import torch
import time
import matplotlib.pyplot as plt

from torch.nn import CrossEntropyLoss
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from Models.NeuralNetwork import NeuralNetwork

LR = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
EPOCHS = 200

acc_list, val_loss_list, train_loss_list, lr_list = [], [], [], []

def get_config() -> tuple[float, torch.device, int]:
    return LR, DEVICE, EPOCHS

def plot_stats_after_training():
    epochs = range(1, len(train_loss_list) + 1)

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10, 7),
                                         gridspec_kw={'height_ratios': [3, 1]},
                                         sharex=True)

    ax_top.plot(epochs, train_loss_list, 'b-', label='Train Loss')
    ax_top.plot(epochs, val_loss_list, 'r-', label='Val Loss')
    ax_top.set_ylabel('Loss')
    ax_top.set_ylim(0, max(max(train_loss_list), max(val_loss_list)) * 1.1)

    ax_acc = ax_top.twinx()
    ax_acc.plot(epochs, acc_list, 'g--', label='Val Acc')
    ax_acc.set_ylabel('Accuracy')
    ax_acc.set_ylim(0.4, 1.0)

    lines_1, labels_1 = ax_top.get_legend_handles_labels()
    lines_2, labels_2 = ax_acc.get_legend_handles_labels()
    ax_top.legend(lines_1 + lines_2, labels_1 + labels_2, loc='center right')

    ax_bot.plot(epochs, lr_list, 'k-')
    ax_bot.set_ylabel('Learning Rate')
    ax_bot.set_xlabel('Epoch')
    ax_bot.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.tight_layout()
    plt.savefig('./plots/training_curves.png')
    plt.show()

@torch.no_grad()
def evaluate(model: NeuralNetwork, loader: DataLoader, loss_fn: CrossEntropyLoss):
    model.eval()
    correct = total = 0
    total_loss = 0.0

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = loss_fn(logits, y)
        total_loss += loss.item()

        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)

    return total_loss / len(loader), correct / total

def train(model: NeuralNetwork, train_loader: DataLoader, test_loader: DataLoader, loss_fn: CrossEntropyLoss, optimizer: Optimizer, scheduler: LRScheduler):
    print(f'Started training on device: {DEVICE}. Running {EPOCHS} epochs. Chosen optimizer: {optimizer.__class__.__name__}')
    print(f'Chosen scheduler: {scheduler.__class__.__name__}')

    for epoch in range(EPOCHS):
        start = time.perf_counter()
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        train_loss = total_loss / len(train_loader)
        val_loss, val_acc = evaluate(model, test_loader, loss_fn)
        lr = scheduler.get_last_lr()[0]
        end = time.perf_counter()

        print(f"Epoch: {epoch:3d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%} | LR: {lr:.6f} | Time taken: {end - start:.4f}s")

        train_loss_list.append(train_loss)
        val_loss_list.append(val_loss)
        acc_list.append(val_acc)
        lr_list.append(lr)