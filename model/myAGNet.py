import torch
import torch.nn as nn
import torch.nn.functional as F
from compressai.layers import GDN
from compressai.models.utils import conv, deconv


class ResBlk(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=num_channels, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=64, out_channels=num_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=num_channels),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=num_channels, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=64, out_channels=num_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=num_channels),
        )

    
    def forward(self, x):
        identity = x
        x = self.conv1(x)
        x = identity + x
        x = F.relu(x, inplace=True)
        x = self.conv2(x)
        x = identity + x
        x = F.relu(x, inplace=True)
        return x
    
class CommonExtractor(nn.Module):
    def __init__(self, in_channels, reduction_ratio=1):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d((1, 1))
        self.compress = nn.Conv2d(in_channels=in_channels, out_channels=in_channels // reduction_ratio, kernel_size=1)
        self.excitation = nn.Conv2d(in_channels=in_channels // reduction_ratio, out_channels=in_channels, kernel_size=1)
        self.extraction = ResBlk(in_channels)
        self.out_conv = nn.Conv2d(in_channels=in_channels, out_channels=in_channels // 2, kernel_size=1)

    def forward(self, x):
        out = self.squeeze(x)
        out = self.compress(out)
        out = F.relu(out)
        out = self.excitation(out)
        out = torch.sigmoid(out)
        x = torch.mul(x, out) 
        x = self.extraction(x)
        x = self.out_conv(x)
        return x

    
class AGNet(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.net_u = ResBlk(num_channels)
        self.net_v = ResBlk(num_channels)
        self.common_extractor = CommonExtractor(in_channels=2*num_channels)
        self.conv_out1 = nn.Sequential(
            nn.Conv2d(in_channels=num_channels, out_channels=num_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=num_channels),
            nn.ReLU(inplace=True),
        )                           
        self.conv_out2 = nn.Sequential(
            nn.Conv2d(in_channels=num_channels, out_channels=num_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=num_channels),
            nn.ReLU(inplace=True),
        )    
    
    def forward(self, x1, x2):
        identity1 = x1
        identity2 = x2
        x1 = self.net_u(x1)
        x2 = self.net_v(x2)
        x = torch.cat([identity1-x1, identity2-x2], dim=1)
        x = self.common_extractor(x)
        out1 = self.conv_out1(x) + x1
        out2 = self.conv_out2(x) + x2
        return out1, out2, x

class PreModel(nn.Module):
    def __init__(self, in_channels=3, num_channels=64):
        super().__init__()
        from .net import FEncoder, FDecoder
        self.fencoder = FEncoder(in_channels=in_channels, num_channels=num_channels)
        self.fdecoder = FDecoder(num_channels=num_channels, out_channels=in_channels)
        self.agnet = AGNet(num_channels=num_channels)

    def forward(self, x1, x2):
        f1 = self.fencoder(x1) # fencoder两个模态共享参数
        f2 = self.fencoder(x2)
        out1, out2, fc = self.agnet(f1,f2)
        out1 = self.fdecoder(out1)
        out2 = self.fdecoder(out2) # 共享参数解码
        return out1, out2, fc



if __name__ == "__main__":
    from thop import profile
    net = PreModel(in_channels=1, num_channels=64)
    input1 = torch.randn(1,1,224,224)
    input2 = torch.randn(1,1,224,224)
    # outnet = net(input1, input2)
    flops, params = profile(net, (input1, input2))
    print(f"FLOPs: {flops}, Parameters: {params}")
