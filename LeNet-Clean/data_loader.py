import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

from config import config

NORMALIZE = transforms.Normalize((0.1307,), (0.3081,))
VALIDATION_SHARE = 0.1
SPLIT_SEED = 42


def get_data_loaders(batch_size=None, augment=True):
    batch_size = batch_size or config["batch_size"]
    augmentation = [transforms.RandomRotation(10), transforms.RandomAffine(0, translate=(0.1, 0.1))]
    test_transform = transforms.Compose([transforms.ToTensor(), NORMALIZE])
    train_transform = transforms.Compose((augmentation if augment else []) + [transforms.ToTensor(), NORMALIZE])

    def mnist(train, transform):
        return torchvision.datasets.MNIST(config["data_dir"], train=train, download=True, transform=transform)

    def test_loader(dataset):
        return DataLoader(dataset, batch_size=config["test_batch_size"], num_workers=4, pin_memory=True)

    train_images, val_images = mnist(True, train_transform), mnist(True, test_transform)
    n_val = int(VALIDATION_SHARE * len(train_images))
    order = torch.randperm(len(train_images), generator=torch.Generator().manual_seed(SPLIT_SEED)).tolist()
    train_loader = DataLoader(
        Subset(train_images, order[n_val:]),
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = test_loader(Subset(val_images, order[:n_val]))
    return train_loader, val_loader, test_loader(mnist(False, test_transform))
