import torch
import torch.optim as optim

from torch.nn import CrossEntropyLoss
from Helpers.DeepLearningUtils import train, get_config, plot_stats_after_training
from Helpers.ImageLoader import ImageLoader
from Models.NeuralNetwork import NeuralNetwork
LR, DEVICE, EPOCHS = get_config()

model = NeuralNetwork(n_classes=10, n_in_channels=3).to(DEVICE)
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=5e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, eta_min=1e-5, T_max=EPOCHS)
loss_fn = CrossEntropyLoss(label_smoothing=0.1)

def main():
    loader = ImageLoader(batch_size=128)
    train_loader, test_loader = loader.create_train_and_test_loaders(num_workers=4)

    train(model, train_loader, test_loader, loss_fn, optimizer, scheduler)
    plot_stats_after_training()

def test_model():
    dummy_input = torch.randn(1, 3, 32, 32).to(DEVICE)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")

if __name__ == '__main__':
    # test_model()
    main()