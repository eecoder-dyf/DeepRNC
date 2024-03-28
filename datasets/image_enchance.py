import os
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
import torch.nn.functional as F
import numpy as np
from torchvision import transforms
import random


class ImageFolder_EN(Dataset):
    def __init__(self, root=Path.home() / "database/RGB-NIR", root_gt = Path.home() / "database/RGB-NIR", split='train', size=(256, 256), channels=3,
                 modal_list=['rgb', 'nir']) -> None:
        super().__init__()
        self.split = split
        self.size = size
        self.root = Path(root) / split
        self.root_gt = Path(root_gt) / split
        self.channels = channels
        if modal_list == None:
            self.modal_list = sorted([x.name for x in self.root.iterdir() if x.is_dir()])
        else:
            self.modal_list = modal_list
        assert len(modal_list) == 2, "Cannot deal with more than two modalities"
        self.file_dict = {}
        self.gt_dict = {}
        for m in self.modal_list:
            m_root = self.root / m
            self.file_dict[m] = sorted([x for x in m_root.iterdir() if x.is_file()])
            self.gt_dict[m] = sorted([x for x in (self.root_gt / m).iterdir() if x.is_file()])

    def __len__(self):
        return len(self.file_dict[self.modal_list[0]])

    def train_transforms(self, input_list):
        input1 = input_list[0]
        H, W = self.size[0], self.size[1]
        if input1.shape[1] >= H and input1.shape[2] >= W:
            x = random.randint(0, input1.shape[1] - H)
            y = random.randint(0, input1.shape[2] - W)
            for i in range(len(input_list)):
                input_list[i] = input_list[i][:, x:x + H, y:y + W]
        else:
            for i in range(len(input_list)):
                input_list[i] = F.pad(input_list[i], (0, W - input_list[i].shape[2], 0, H - input_list[i].shape[1]), mode='constant')
        flip = (random.random() > 0.5)
        if flip:
            for i in range(len(input_list)):
                input_list[i] = transforms.functional.hflip(input_list[i])
        return input_list

    def __getitem__(self, index):
        input_list = [None, None]
        gt_list = [None, None]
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
        for i in (0, 1):
            out_dict = {}
            m = self.modal_list[i]
            if self.channels == 3:
                img = Image.open(self.gt_dict[m][index]).convert('RGB')
            else:
                img = Image.open(self.gt_dict[m][index]).convert('L')
            img = transforms.ToTensor()(img)
            out_dict['modal'] = m
            out_dict['file'] = self.gt_dict[m][index].__str__()
            out_dict['data'] = img
            gt_list[i] = out_dict

        
        if self.split == 'train':
            input_data = [input_list[0]['data'], input_list[1]['data'], gt_list[0]['data'], gt_list[1]['data']]
            input_data = self.train_transforms(input_data)
            input_list[0]['data'], input_list[1]['data'], gt_list[0]['data'], gt_list[1]['data'] = input_data
        elif self.split == 'val':
            for i in range(2):
                input_list[i]['data'] = transforms.CenterCrop(self.size)(input_list[i]['data'])
                gt_list[i]['data'] = transforms.CenterCrop(self.size)(gt_list[i]['data'])
        else:
            input_list = input_list
            gt_list = gt_list

        return input_list, gt_list


if __name__ == "__main__":
    dataset = ImageFolder_EN(root="/home/dyf/database/RGB-NIR_enhance/lambda_0.025")
    x, y = dataset.__getitem__(0)
    for i in range(len(x)):
        print(x[i]['file'])
        print(y[i]['file'])
