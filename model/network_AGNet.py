import torch
import torch.nn as nn
import torch.nn.functional as F
import time

class ParamModule(nn.Module):
    def __init__(self, num):
        super().__init__()
        self.param = nn.Parameter(torch.tensor(num))
    def forward(self):
        return self.param

class Prediction(nn.Module):
    def __init__(self, num_channels):
        super(Prediction, self).__init__()
        self.num_layers = 4
        self.in_channel = num_channels
        self.kernel_size = 3
        self.num_filters = 64
        self.padding = 1

        self.layer_in = nn.Conv2d(in_channels=self.in_channel, out_channels=self.num_filters,
                                  kernel_size=self.kernel_size, padding=self.padding, stride=1, bias=False)
        nn.init.xavier_uniform_(self.layer_in.weight.data)
        self.lam_in = nn.Parameter(torch.Tensor([0.01]))

        self.lam_i = nn.ModuleList()
        self.layer_down = nn.ModuleList()
        self.layer_up = nn.ModuleList()
        for i in range(self.num_layers):
            # down_conv = 'down_conv_{}'.format(i)  #
            # up_conv = 'up_conv_{}'.format(i)
            # lam_id = 'lam_{}'.format(i)
            layer_2 = nn.Conv2d(in_channels=self.num_filters, out_channels=self.in_channel,
                                kernel_size=self.kernel_size, padding=self.padding, stride=1, bias=False)
            nn.init.xavier_uniform_(layer_2.weight.data)
            # setattr(self, down_conv, layer_2)
            # self.layer_down.append(getattr(self, down_conv))
            self.layer_down.append(layer_2)
            layer_3 = nn.Conv2d(in_channels=self.in_channel, out_channels=self.num_filters,
                                kernel_size=self.kernel_size, padding=self.padding, stride=1, bias=False)
            nn.init.xavier_uniform_(layer_3.weight.data)
            # setattr(self, up_conv, layer_3)
            # self.layer_up.append(getattr(self, up_conv))
            self.layer_up.append(layer_3)

            lam_ = ParamModule(0.01)
            # setattr(self, lam_id, lam_)
            # self.lam_i.append(getattr(self, lam_id))
            self.lam_i.append(lam_)
        # print(self.layer_down)

    def forward(self, mod):
        p1 = self.layer_in(mod)
        tensor = torch.mul(torch.sign(p1), F.relu(torch.abs(p1) - self.lam_in))
        for i in range(self.num_layers):
            p3 = self.layer_down[i](tensor)
            p4 = self.layer_up[i](p3)
            p5 = tensor - p4
            p6 = torch.add(p1, p5)
            tensor = torch.mul(torch.sign(p6), F.relu(torch.abs(p6) - self.lam_i[i]()))
        return tensor

class AGNet(nn.Module):
    def __init__(self, num_channels):
        super(AGNet, self).__init__()
        self.channel = num_channels
        self.num_filters = num_channels
        self.kernel_size = 3
        self.padding = 1

        self.net_u = Prediction(num_channels=self.channel)
        self.conv_u = nn.Conv2d(in_channels=self.num_filters, out_channels=self.channel, kernel_size=self.kernel_size,
                                stride=1, padding=self.padding, bias=False)
        nn.init.xavier_uniform_(self.conv_u.weight.data)
        self.net_v = Prediction(num_channels=self.channel)
        self.conv_v = nn.Conv2d(in_channels=self.num_filters, out_channels=self.channel, kernel_size=self.kernel_size,
                                stride=1, padding=self.padding, bias=False)
        nn.init.xavier_uniform_(self.conv_v.weight.data)
        self.net_ck = Prediction(num_channels=self.channel)
        self.conv_x_ck = nn.Conv2d(in_channels=self.num_filters, out_channels=self.channel,
                                   kernel_size=self.kernel_size,
                                   stride=1, padding=self.padding, bias=False)
        self.conv_y_ck = nn.Conv2d(in_channels=self.num_filters, out_channels=self.channel,
                                   kernel_size=self.kernel_size,
                                   stride=1, padding=self.padding, bias=False)
        self.net_z = Prediction(num_channels=2 * self.channel)


    def forward(self, x, y):
        u = self.net_u(x)
        v = self.net_v(y)
        # print(u.size())
        p_x = x - self.conv_u(u)
        p_y = y - self.conv_v(v)
        p_xy = torch.cat((p_x, p_y), dim=1)
        # print(p_x.size())
        c_k = self.net_z(p_xy)

        x_hat = self.conv_u(u) + self.conv_x_ck(c_k)
        y_hat = self.conv_v(v) + self.conv_y_ck(c_k)

        return x_hat,y_hat,c_k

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
    
if __name__ == '__main__':
    from thop import profile
    net = AGNet()
    input1 = torch.randn(1,1,224,224)
    input2 = torch.randn(1,1,224,224)
    flops, params = profile(net, (input1, input2))
    print(f"FLOPs: {flops}, Parameters: {params}")
