import torch
from PIL import Image


class Tester:
    def __init__(self, model, weights_path, device, transform, idx_to_class=None):
        self.model = model
        self.device = device
        self.transform = transform
        self.idx_to_class = idx_to_class or {}

        self.model.load_state_dict(
            torch.load(weights_path, map_location=self.device, weights_only=False))
        self.model.eval()


    def infer(self, image_path: str):
        image = Image.open(image_path).convert("L")
        image = self.transform(image)
        image = image.unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(image)
            probs = torch.nn.functional.softmax(output, dim=1)
            conf, pred = torch.max(probs, dim=1)

        pred_idx = int(pred.item())
        pred_label = self.idx_to_class.get(pred_idx, str(pred_idx))
        return pred_label, float(conf.item())
    
class TesterV2:
    def __init__(self, model, weights_path, loader, transforms, device):
        self.model = model
        self.loader = loader
        self.transforms = transforms
        self.device = device

        self.model.load_state_dict(
            torch.load(weights_path, weights_only=False, map_location=self.model.device))
        self.model.eval()
