import click
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data_loaders.image_loader import ImageDataset
from src.models.ocr_base import OcrBase
from src.testers.tester import ModelTester
from src.trainers.model_trainer import Trainer
from src.utils.transforms.transforms import TRF32


class Controller:
    def __init__(
        self,
        train_data_path: str = "./assets/ocr-dataset/data/training_data",
        valid_data_path: str = "./assets/ocr-dataset/data/testing_data",
        batch_size: int = 64,
        learning_rate: float = 1e-5,
        num_epochs: int = 20,
        weights_path: str = "./assets/weights/best_ocr_model.pth",
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = TRF32
        self.num_epochs = num_epochs
        self.weights_path = weights_path

        dataset_train = ImageDataset(train_data_path, self.transform)
        dataset_valid = ImageDataset(valid_data_path, self.transform)

        self.train_loader = DataLoader(dataset_train, batch_size=batch_size, shuffle=True)
        self.val_loader = DataLoader(dataset_valid, batch_size=batch_size, shuffle=False)
        self.classes = dataset_train.classes
        self.idx_to_class = {idx: cls for idx, cls in enumerate(self.classes)}

        self.model = OcrBase(len(self.classes)).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

    def train(self):
        trainer = Trainer(
            self.model,
            self.train_loader,
            self.val_loader,
            self.criterion,
            self.optimizer,
            self.device,
            num_epochs=self.num_epochs,
            save_path=self.weights_path,
        )

        trainer.fit()

    def tester(self, image: str, weights_path: str | None = None):
        tester = ModelTester(
            self.model,
            weights_path or self.weights_path,
            self.device,
            self.transform,
            self.idx_to_class
        )

        pred_label, conf = tester.infer(image)
        print(f"Predicted: {pred_label}, Confidence: {conf:.4f}")
        return pred_label, conf


@click.group()
def cli():
    """OCR application CLI."""


@cli.command()
@click.option("--train-data-path", default="./assets/ocr-dataset/data/training_data", show_default=True, type=click.Path(exists=True, file_okay=False))
@click.option("--valid-data-path", default="./assets/ocr-dataset/data/testing_data", show_default=True, type=click.Path(exists=True, file_okay=False))
@click.option("--batch-size", default=64, show_default=True, type=int)
@click.option("--learning-rate", default=1e-5, show_default=True, type=float)
@click.option("--num-epochs", default=20, show_default=True, type=int)
@click.option("--weights-path", default="./assets/weights/best_ocr_model.pth", show_default=True, type=click.Path(dir_okay=False))
def train(train_data_path, valid_data_path, batch_size, learning_rate, num_epochs, weights_path):
    controller = Controller(
        train_data_path=train_data_path,
        valid_data_path=valid_data_path,
        batch_size=batch_size,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        weights_path=weights_path,
    )
    controller.train()


@cli.command(name="test")
@click.argument("image", type=click.Path(exists=True, dir_okay=False))
@click.option("--train-data-path", default="./assets/ocr-dataset/data/training_data", show_default=True, type=click.Path(exists=True, file_okay=False))
@click.option("--valid-data-path", default="./assets/ocr-dataset/data/testing_data", show_default=True, type=click.Path(exists=True, file_okay=False))
@click.option("--batch-size", default=64, show_default=True, type=int)
@click.option("--learning-rate", default=1e-5, show_default=True, type=float)
@click.option("--weights-path", default="./assets/weights/best_ocr_model.pth", show_default=True, type=click.Path(exists=True, dir_okay=False))
def test_command(image, train_data_path, valid_data_path, batch_size, learning_rate, weights_path):
    controller = Controller(
        train_data_path=train_data_path,
        valid_data_path=valid_data_path,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weights_path=weights_path,
    )
    controller.tester(image=image, weights_path=weights_path)


if __name__ == "__main__":
    cli()

