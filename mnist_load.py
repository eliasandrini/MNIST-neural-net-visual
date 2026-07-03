import torchvision
import torchvision.transforms as transforms
import torch
import numpy as np
from urllib import request
import gzip
import os


def torch_data_loaders(dataset=torchvision.datasets.MNIST, batch_size: int = 200):
    """
    Returns training and validation PyTorch data loaders for the specified dataset

    :param dataset: Dataset class to load (default: MNIST)
    :param batch_size: Number of samples per batch
    """

    # transformation from PIL image to tensor, normalization, and flattening
    transform = transforms.Compose([
        transforms.ToTensor(),  # Automatically loads images as [1, 28, 28] and scales pixels to [0, 1]
        transforms.Normalize((0.1307,), (0.3081,))  # Standard MNIST mean and std
    ])

    train_set = dataset('./data', train=True, transform=transform, download=True)
    validation_set = dataset('./data', train=False, transform=transform, download=True)
    
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    validation_loader = torch.utils.data.DataLoader(validation_set, batch_size=batch_size, shuffle=False)

    return train_loader, validation_loader


def numpy_data_loaders(training=True):
    """
    Returns training and validation data loaders using NumPy arrays

    :param training: Whether to load the training set (True) or test set (False)
    :return: Tuple of (images, labels)
    """
    filenames = {
        "training_images": "train-images-idx3-ubyte.gz",
        "test_images": "t10k-images-idx3-ubyte.gz",
        "training_labels": "train-labels-idx1-ubyte.gz",
        "test_labels": "t10k-labels-idx1-ubyte.gz",
    }
    directory = "./data/"

    name = "training" if training else "test"
    key = name + "_images"
    image_path = filenames[key]
    if not os.path.exists(os.path.join(directory, image_path)):
        download_mnist(image_path, directory)
    with gzip.open(os.path.join(directory, image_path), "rb") as f:
        images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28 * 28)

    key = name + "_labels"
    label_path = filenames[key]
    if not os.path.exists(os.path.join(directory, label_path)):
        download_mnist(label_path, directory)
    with gzip.open(os.path.join(directory, label_path), "rb") as f:
        labels = np.frombuffer(f.read(), np.uint8, offset=8)

    return images, labels


def download_mnist(filename, directory="./data/"):
    """
    Downloads the specified MNIST file from github
    """
    base_url = "https://github.com/fgnt/mnist/raw/master/"
    url = base_url + filename
    print(f"Downloading {url} ...")
    request.urlretrieve(base_url + filename, os.path.join(directory, filename))
    print("Download complete.")