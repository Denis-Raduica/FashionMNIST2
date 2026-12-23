from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_loader(batch_size=128, root="data", num_workers=2):
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.5,), (0.5,))])  # [-1, 1]
    data = datasets.FashionMNIST(root, train=True, download=True, transform=tf)
    return DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=True,
                      num_workers=num_workers, pin_memory=True,
                      persistent_workers=num_workers > 0)
