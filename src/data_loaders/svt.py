import xml.etree.ElementTree as ElementTree

import torch
from torch.utils.data import Dataset
from PIL import Image


class ImageDataset(Dataset):
    def __init__(self, img_dir: str, ann_file: str, transform=None):
        self.img_dir = img_dir
        self.ann_file = ann_file

        self.imgs = []
        self.anns = {}

        self.transform = transform
        self.parse_xml()

    def parse_xml(self):
        tree = ElementTree.parse(self.ann_file) 
        root = tree.getroot()

        for image in root.findall('image'):
            path = image.find('imageName').text # type: ignore
            bbox = image.find('taggedRectangles')
            self.imgs.append(path)

            self.anns[path] = []
            for rect in bbox.findall('taggedRectangle'): # type: ignore
                self.anns[path].append([int(rect.get('x')), int(rect.get('y')), int(rect.get('width')), int(rect.get('height')), rect.find('tag').text]) # type: ignore


    def __len__(self):
        return len(self.anns)

    def __getitem__(self, idx):
        el = self.imgs[idx]

        image = Image.open(self.img_dir + el).convert("L")
        anns = self.anns[el]

        anns = [[ann[0] / image.size[0], ann[1] / image.size[1], ann[2] / image.size[0], ann[3] / image.size[1]] for ann in anns]


        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(anns[0])


if __name__ == "__main__":
    dataset = ImageDataset("/home/kirill/Projects/py/cv-ocr/assets/svt/svt1/", "/home/kirill/Projects/py/cv-ocr/assets/svt/svt1/train.xml")
    print(dataset[0])
    print(len(dataset))