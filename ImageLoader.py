from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torchvision.transforms.functional as tf


def _rotate_ccw90(img):
    return tf.rotate(img, -90)


def _hflip(img):
    return tf.hflip(img)


class ImageLoader:
    def __init__(self, batch_size: int = 64, drop_last_train: bool = True):
        self.batch_size = batch_size
        self.drop_last_train = drop_last_train

    def create_train_and_test_loaders(self, num_workers: int = 2) -> tuple[DataLoader, DataLoader]:
        training_transformation = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            # transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.2)),
        ])

        test_transformation = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])

        train_mnist = datasets.CIFAR10(root='data', train=True, transform=training_transformation, download=True)
        test_mnist = datasets.CIFAR10(root='data', train=False, transform=test_transformation, download=True)

        train_loader = DataLoader(train_mnist, shuffle=True, num_workers=num_workers,
                                  batch_size=self.batch_size, drop_last=self.drop_last_train)

        test_loader = DataLoader(test_mnist, shuffle=False, num_workers=num_workers,
                                 batch_size=self.batch_size)

        return train_loader, test_loader