from pathlib import Path

from torchvision.datasets import CIFAR10


def main() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    for train in (True, False):
        CIFAR10(root=str(data_dir), train=train, download=True)

    print(f"CIFAR-10 downloaded to {data_dir}")


if __name__ == "__main__":
    main()