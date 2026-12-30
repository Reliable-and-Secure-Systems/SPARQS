import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from config import config

NORMALIZE = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))


def get_data_loaders(batch_size=None, augment=True):
    batch_size = batch_size or config["batch_size"]
    augmentation = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
    ]
    test_transform = transforms.Compose([transforms.ToTensor(), NORMALIZE])
    train_transform = transforms.Compose((augmentation if augment else []) + [transforms.ToTensor(), NORMALIZE])

    def cifar10(train, transform):
        return torchvision.datasets.CIFAR10(config["data_dir"], train=train, download=True, transform=transform)

    def loader(dataset, size, shuffle):
        return DataLoader(dataset, batch_size=size, shuffle=shuffle, num_workers=4, pin_memory=True)

    full_train = cifar10(True, train_transform)
    n_train = int(0.9 * len(full_train))
    train, val = torch.utils.data.random_split(full_train, [n_train, len(full_train) - n_train])
    test = cifar10(False, test_transform)
    return (
        loader(train, batch_size, True),
        loader(val, batch_size, False),
        loader(test, config["test_batch_size"], False),
    )
