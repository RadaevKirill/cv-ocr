import torch
import torch.nn as nn


class Trainer:
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        num_epochs=20,
        save_path="./assets/weights/best_ocr_model.pth"
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.num_epochs = num_epochs
        self.save_path = save_path

        self.best_val_acc = 0.0

    @staticmethod
    def accuracy(outputs, labels):
        _, preds = torch.max(outputs, dim=1)
        return (preds == labels).sum().item()
    
    @staticmethod
    def iou(outputs, labels):
        x1_1, y1_1, w1, h1 = outputs
        x1_2, y1_2, w2, h2 = labels

        x2_1 = x1_1 + w1
        y2_1 = y1_1 + h1
        x2_2 = x1_2 + w2
        y2_2 = y1_2 + h2

        inter_x1 = max(x1_1, x1_2)
        inter_y1 = max(y1_1, y1_2)
        inter_x2 = min(x2_1, x2_2)
        inter_y2 = min(y2_1, y2_2)

        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)

        inter_area = inter_w * inter_h
        area1 = w1 * h1
        area2 = w2 * h2
        union_area = area1 + area2 - inter_area

        if union_area == 0:
            return 0.0

        return inter_area / union_area

    def train_epoch(self):
        self.model.train()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for images, labels in self.train_loader:
            images = images.to(self.device)

            if isinstance(labels, list):
                labels = torch.tensor(labels).to(self.device)
            else:
                labels = labels.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * images.size(0)
            if labels.ndim == 2:
                for output, label in zip(outputs, labels):
                    total_correct += self.iou(output.cpu().detach().numpy(), label.cpu().detach().numpy()) > 0.5
                total_samples += len(labels)
            else:
                total_correct += self.accuracy(outputs, labels)
                total_samples += labels.size(0)

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples

        return avg_loss, avg_acc

    def validate_epoch(self):
        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item() * images.size(0)
                if labels.ndim == 2:
                    for output, label in zip(outputs, labels):
                        total_correct += self.iou(output.cpu().detach().numpy(), label.cpu().detach().numpy()) > 0.5
                    total_samples += len(labels)
                else:
                    total_correct += self.accuracy(outputs, labels)
                    total_samples += labels.size(0)

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples

        return avg_loss, avg_acc

    def fit(self):
        for epoch in range(self.num_epochs):
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate_epoch()

            print(
                f"Epoch [{epoch + 1}/{self.num_epochs}]: \t "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
            )

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                torch.save(self.model.state_dict(), self.save_path)

        print(f"\nBest Validation Accuracy: {self.best_val_acc:.4f}")



