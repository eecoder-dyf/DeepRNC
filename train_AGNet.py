import os
import glob
import cv2
import time
import torch
import random
import matplotlib
import numpy as np
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.nn import MSELoss
from model.cunet_plus import CUNet_plus
from torchvision import transforms
from torch.utils.data import DataLoader
from datasets.image_mm import ImageFolder_MM
import os.path as osp
import sys
from utils.tools import *
from compressai.utils.eval_model.__main__ import compute_metrics
from pathlib import Path

model_path = 'exp_cunet_plus_v2'
os.makedirs(model_path, exist_ok=True)
model_latest = os.path.join(model_path, 'last.pth')
model_best = os.path.join(model_path, 'best.pth')


def view_tensor(data, path, name):
    data = data.squeeze(0)
    if data.shape[0] > 3:
        data = data.transpose(0, 2)
        data = torch.nn.functional.avg_pool1d(data, data.shape[2])
        data = data.transpose(0, 2)
    os.makedirs(path, exist_ok=True)
    reimage = data.cpu().clone()
    reimage = torch.abs(reimage)
    reimage[reimage > 1.0] = 1.0
    # reimage = reimage.squeeze(0)
    reimage = transforms.ToPILImage()(reimage)
    print(f"saving {name}")
    reimage.save(osp.join(path, name + '.png'))


class Trainer:
    def __init__(self):
        self.epoch = 1000
        self.batch_size = 4
        self.patch_size = [512, 512]
        self.criterion = MSELoss(reduction='mean')
        self.lr = 0.0001
        self.path = Path.home() / 'database/RGB-NIR'
        self.train_set = ImageFolder_MM(self.path, split='train', size=self.patch_size, channels=1)
        self.train_loader = DataLoader(self.train_set, batch_size=self.batch_size,
                                       shuffle=True, num_workers=0)
        self.test_set = ImageFolder_MM(self.path, split='test', size=self.patch_size, channels=1)
        self.test_loader = DataLoader(self.test_set, batch_size=1,
                                      shuffle=False, num_workers=0)
        device_ids = list(range(torch.cuda.device_count()))
        torch.cuda.set_device('cuda:{}'.format(device_ids[0]))
        self.model = CUNet_plus(num_channels=1, num_filters=64)
        self.model = CustomDataParallel(self.model, device_ids)
        self.model = self.model.cuda(device=device_ids[0])
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=30, gamma=0.9)
        self.train_loss = []
        self.test_loss = []
        self.val_psnr = []
        self.best_loss = float('inf')

    def train(self):
        seed = random.randint(1, 1000)
        print("===> Random Seed: [%d]" % seed)
        random.seed(seed)
        torch.manual_seed(seed)
        if os.path.exists(model_best):
            state = torch.load(model_best)
            self.model.load_state_dict(state['model'])
            print(f'load model {model_best}')
        for ep in range(1, self.epoch + 1):
            self.model.train()
            epoch_loss = []
            for batch, inputs in enumerate(self.train_loader):
                input1, input2 = inputs[0], inputs[1]
                input1 = input1['data'].cuda()
                input2 = input2['data'].cuda()
                self.optimizer.zero_grad()
                torch.cuda.synchronize()
                start_time = time.time()
                noise_level = 0.1
                input1_n = input1 + torch.randn_like(input1) * noise_level
                input2_n = input2 + torch.randn_like(input2) * noise_level * 0
                _, _, x_u, x_c, y_u, y_c, _ = self.model(input1_n, input2_n)
                x_hat = x_u + x_c
                y_hat = y_u + y_c
                loss1 = 1000 * self.criterion(input1, x_hat) + 1000 * self.criterion(input2, y_hat)
                epoch_loss.append(loss1.item())
                loss1.backward()
                self.optimizer.step()
                torch.cuda.synchronize()
                end_time = time.time()
                if batch % 10 == 0 and batch != 0:
                    print('Epoch:{}\tcur/all:{}/{}\tAvg Loss:{:.4f}\tTime:{:.2f}'.format(ep, batch,
                                                                                         len(self.train_loader),
                                                                                         loss1.item(),
                                                                                         end_time - start_time))
            self.scheduler.step()
            self.train_loss.append(np.mean(epoch_loss))
            if np.mean(epoch_loss) < self.best_loss:
                self.best_loss = np.mean(epoch_loss)
                best = True
            else:
                best = False
            state = {
                'model': self.model.state_dict(),
                'train_loss': self.train_loss
            }
            torch.save(state, os.path.join(model_path, 'last.pth'))
            if best:
                print('===> Save best model!')
                torch.save(state, os.path.join(model_path, 'best.pth'))
        print('===> Finished Training!')

    def test(self, ep):
        state = torch.load(os.path.join(model_path, str(ep) + '.pth'))
        self.model.load_state_dict(state['model'])
        print("loal trained model ok")
        self.model.eval()
        with torch.no_grad():
            testepoch_loss = []
            psnr1 = []
            psnr2 = []
            for batch, input in enumerate(self.test_loader):
                input1, input2 = input[0], input[1]
                input1 = input1['data'].cuda()
                input2 = input2['data'].cuda()
                input1_n = input1 + torch.randn_like(input1) * 0
                input2_n = input2 + torch.randn_like(input2) * 0
                _, _, x_u, x_c, y_u, y_c, _ = self.model(input1_n, input2_n)
                x_hat = x_u + x_c
                y_hat = y_u + y_c
                view_tensor(x_u, osp.join(model_path, 'xu'), str(batch))
                view_tensor(y_u, osp.join(model_path, 'yu'), str(batch))
                # view_tensor(x_hat, osp.join(model_path, 'x_hat'), str(batch))
                # view_tensor(y_hat, osp.join(model_path, 'y_hat'), str(batch))
                view_tensor(x_c, osp.join(model_path, 'xc'), str(batch))
                view_tensor(y_c, osp.join(model_path, 'yc'), str(batch))
                
                # view_tensor(input1_n, osp.join(model_path, 'input1'), str(batch))
                # view_tensor(input2_n, osp.join(model_path, 'input2'), str(batch))
                loss1 = 1000 * self.criterion(input1, x_hat) + 1000 * self.criterion(input2, y_hat)
                metric1 = compute_metrics(input1, x_hat)
                metric2 = compute_metrics(input2, y_hat)

                testepoch_loss.append(loss1.item())
                psnr1.append(metric1['psnr'])
                psnr2.append(metric2['psnr'])

            print(f"PSNR1:{np.mean(psnr1)}, PSNR2:{np.mean(psnr2)}")
            # if np.mean(testepoch_loss) < self.best_loss:
            #     torch.save(state, os.path.join(model_path, 'best.pth'))
            #     print('Covered!')
            #     self.best_loss = np.mean(testepoch_loss)
            # self.test_loss.append(np.mean(testepoch_loss))
        return self.test_loss


if __name__ == "__main__":
    trainer = Trainer()
    if len(sys.argv) > 1:
        trainer.test(sys.argv[1])
    else:
        trainer.train()
