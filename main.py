import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from src.testers.tester import Tester
from src.trainers.model_trainer import Trainer

class Controller:
    def __init__(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, criterion, optimizer):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model.to(self.device)
        self.criterion = criterion
        self.optimizer = optimizer

        self.train_loader = train_loader
        self.valid_loader = val_loader

    def train(self, num_epochs=20):
        trainer = Trainer(
            self.model,
            self.train_loader,
            self.valid_loader,
            self.criterion,
            self.optimizer,
            self.device,
            num_epochs=num_epochs
        )

        trainer.fit()

    def test(self, image: str, weights_path: str, transform, idx_to_class=None):
        tester = Tester(self.model, weights_path, self.device, transform, idx_to_class)

        pred_label, conf = tester.infer(image)
        print(f"Predicted: {pred_label}, Confidence: {conf:.4f}")
        return pred_label, conf


if __name__ == "__main__":
    # Transforms
    from src.utils.transforms import Image32on32
    from src.utils.transforms import Image64on64
    from src.utils.transforms import Image128on128
    from src.utils.transforms import Image256on256
    
    # Models
    from src.models.bbox_base import BboxBase
    from src.models.ocr_base import OcrBase

    # Datasets
    from src.data_loaders.standard_ocr import ImageDataset
    from src.data_loaders.msra import ImageDataset as MSRADataset
    from src.data_loaders.svt import ImageDataset as SVTDataset

    model = BboxBase()

    ex = Controller(
        model=model,
        train_loader=DataLoader(ImageDataset('./assets/archive/data/training_data', Image32on32), batch_size=64, shuffle=True),
        val_loader=DataLoader(ImageDataset('./assets/archive/data/testing_data', Image32on32), batch_size=64, shuffle=False),
        criterion=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-5)
    )

    ex = Controller(
        model=model,
        train_loader=DataLoader(SVTDataset("/home/kirill/Projects/py/cv-ocr/assets/svt/svt1/", "/home/kirill/Projects/py/cv-ocr/assets/svt/svt1/train.xml", Image32on32), batch_size=1, shuffle=True),
        val_loader=DataLoader(SVTDataset("/home/kirill/Projects/py/cv-ocr/assets/svt/svt1/", "/home/kirill/Projects/py/cv-ocr/assets/svt/svt1/test.xml", Image32on32), batch_size=1, shuffle=False),
        criterion=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-5)
    )

    ex.train(num_epochs=20)
    # ex.test('./assets/archive/data/testing_data/2/28600.png', './assets/weights/best_ocr_model.pth', Image32on32, idx_to_class={i: str(i) for i in range(10)})



