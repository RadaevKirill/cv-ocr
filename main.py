import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data_loaders.image_loader import ImageDataset
from src.models.ocr_base import OcrBase
from src.testers.tester import ModelTester
from src.trainers.model_trainer import Trainer


class Controller:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        self.model = OcrBase(36).to(self.device )
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-5)
        print(self.model.parameters())

        dataset_train = ImageDataset('./assets/ocr-dataset/data/training_data', self.transform)
        dataset_valid = ImageDataset('./assets/ocr-dataset/data/testing_data', self.transform)

        self.train_loader = DataLoader(dataset_train, batch_size=64, shuffle=True)
        self.val_loader = DataLoader(dataset_valid, batch_size=64, shuffle=False)
        self.classes = dataset_train.classes
        self.idx_to_class = {idx: cls for idx, cls in enumerate(self.classes)}

    def train(self):
        trainer = Trainer(
            self.model,
            self.train_loader,
            self.val_loader,
            self.criterion,
            self.optimizer,
            self.device,
            num_epochs=20
        )

        trainer.fit()

    def tester(self, image: str, weights_path: str = "./assets/weights/best_ocr_model.pth"):
        tester = ModelTester(
            self.model,
            weights_path,
            self.device,
            self.transform,
            self.idx_to_class
        )
        pred_label, conf = tester.infer(image)
        print(f"Predicted: {pred_label}, Confidence: {conf:.4f}")
        return pred_label, conf



if __name__ == "__main__":
    # Controller().train()
    Controller().tester('/home/kirill/Projects/py/ocr/assets/ocr-dataset/data2/testing_data/O/43260.png')



