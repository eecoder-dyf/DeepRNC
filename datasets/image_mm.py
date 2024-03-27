import os
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
import torch.nn.functional as F
import numpy as np
from torchvision import transforms
import random


class ImageFolder_MM(Dataset):
    def __init__(self, root=Path.home() / "database/RGB-NIR", split='train', size=None, channels=3,
                 modal_list=['rgb', 'nir']) -> None:
        super().__init__()
        self.split = split
        self.size = size
        self.root = Path(root) / split
        self.channels = channels
        if modal_list == None:
            self.modal_list = sorted([x.name for x in self.root.iterdir() if x.is_dir()])
        else:
            self.modal_list = modal_list
        assert len(modal_list) == 2, "Cannot deal with more than two modalities"
        self.file_dict = {}
        for m in self.modal_list:
            m_root = self.root / m
            self.file_dict[m] = sorted([x for x in m_root.iterdir() if x.is_file()])

    def __len__(self):
        return len(self.file_dict[self.modal_list[0]])

    def train_transforms(self, input1, input2):
        H, W = self.size[0], self.size[1]
        if input1.shape[1] >= H and input1.shape[2] >= W:
            x = random.randint(0, input1.shape[1] - H)
            y = random.randint(0, input1.shape[2] - W)
            output1 = input1[:, x:x + H, y:y + W]
            output2 = input2[:, x:x + H, y:y + W]
        else:
            output1 = F.pad(input1, (0, W - input1.shape[2], 0, H - input1.shape[1]), mode='constant')
            output2 = F.pad(input2, (0, W - input2.shape[2], 0, H - input2.shape[1]), mode='constant')
        flip = (random.random() > 0.5)
        if flip:
            output1 = transforms.functional.hflip(output1)
            output2 = transforms.functional.hflip(output2)
        return output1, output2

    def __getitem__(self, index):
        input_list = [None, None]
        for i in (0, 1):
            out_dict = {}
            m = self.modal_list[i]
            if self.channels == 3:
                img = Image.open(self.file_dict[m][index]).convert('RGB')
            else:
                img = Image.open(self.file_dict[m][index]).convert('L')
            img = transforms.ToTensor()(img)
            out_dict['modal'] = m
            out_dict['file'] = self.file_dict[m][index].__str__()
            out_dict['data'] = img
            input_list[i] = out_dict
        if self.split == 'train' and self.size is not None:
            input_list[0]['data'], input_list[1]['data'] = self.train_transforms(input_list[0]['data'], input_list[1]['data'])
        elif self.split == 'val' and self.size is not None:
            input_list[0]['data'], input_list[1]['data'] = transforms.CenterCrop(self.size)(input_list[0]['data']), transforms.CenterCrop(self.size)(input_list[1]['data'])
        else:
            input_list = input_list

        return input_list


if __name__ == "__main__":
    dataset = ImageFolder_MM()
    x = dataset.__getitem__(0)
    print(x[0]['modal'])
