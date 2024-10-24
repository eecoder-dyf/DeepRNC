import torch
import torch.nn as nn
import torch.nn.functional as F

class ParamModule(nn.Module):
    def __init__(self, num):
        super().__init__()
        self.param = nn.Parameter(torch.tensor(num))
    def forward(self):
        return self.param

class Prediction(nn.Module):
    def __init__(self, num_channels, filters):
        super(Prediction, self).__init__()
        self.num_layers = 4
        self.in_channel = num_channels
        self.kernel_size = 3
        self.num_filters = filters
        self.padding=1

        self.layer_in = nn.Conv2d(in_channels=self.in_channel, out_channels=self.num_filters,
                                 kernel_size=self.kernel_size, padding=self.padding, stride=1, bias=False)
        nn.init.xavier_uniform_(self.layer_in.weight.data)
        self.lam_in = ParamModule(0.01)
        self.lam_i = nn.ModuleList()
        self.layer_down = nn.ModuleList()
        self.layer_up = nn.ModuleList()
        for i in range(self.num_layers):
            # down_conv = 'down_conv_{}'.format(i)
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

    def forward(self, mod):
        p1 = self.layer_in(mod)
        tensor = torch.mul(torch.sign(p1), F.relu(torch.abs(p1) - self.lam_in()))

        for i in range(self.num_layers):
            p3 = self.layer_down[i](tensor)
            p4 = self.layer_up[i](p3)
            p5 = tensor - p4
            p6 = torch.add(p1, p5)
            tensor = torch.mul(torch.sign(p6), F.relu(torch.abs(p6) - self.lam_i[i]()))
        return tensor


class decoder(nn.Module):
    def __init__(self, filters, channel):
        super(decoder, self).__init__()
        self.channel = channel
        self.kernel_size = 3
        self.filters = filters
        self.padding=1
        self.conv_1 = nn.Conv2d(in_channels=self.filters, out_channels=self.channel, kernel_size=self.kernel_size,stride=1, padding=self.padding, bias=False)
        nn.init.xavier_uniform_(self.conv_1.weight.data)
        self.conv_2 = nn.Conv2d(in_channels=self.filters, out_channels=self.channel, kernel_size=self.kernel_size,stride=1, padding=self.padding, bias=False)
        nn.init.xavier_uniform_(self.conv_2.weight.data)

    def forward(self, u, z):
        rec_u = self.conv_1(u)
        rec_z = self.conv_2(z)
        z_rec = rec_u + rec_z
        return z_rec, rec_u, rec_z


class CUNet_plus(nn.Module):
    def __init__(self, num_channels, num_filters):
        super(CUNet_plus, self).__init__()
        self.channel = num_channels
        self.num_filters = num_filters
        self.kernel_size = 9
        self.padding= 4
        self.net_u1 = Prediction(num_channels=self.channel, filters=self.num_filters)
        self.net_u2 = Prediction(num_channels=self.channel, filters=self.num_filters)
        self.conv_u1 = nn.Conv2d(in_channels=self.num_filters, out_channels=self.channel, kernel_size=self.kernel_size,stride=1, padding=self.padding, bias=False)
        nn.init.xavier_uniform_(self.conv_u1.weight.data)
        self.conv_u2 = nn.Conv2d(in_channels=self.num_filters, out_channels=self.channel, kernel_size=self.kernel_size,stride=1,padding=self.padding,bias=False)
        nn.init.xavier_uniform_(self.conv_u2.weight.data)
        self.net_v1 = Prediction(num_channels=self.channel, filters=self.num_filters)
        self.net_v2 = Prediction(num_channels=self.channel, filters=self.num_filters)
        self.conv_v1 = nn.Conv2d(in_channels=self.num_filters, out_channels=self.channel, kernel_size=self.kernel_size,stride=1, padding=self.padding, bias=False)
        nn.init.xavier_uniform_(self.conv_v1.weight.data)
        self.conv_v2 = nn.Conv2d(in_channels=self.num_filters, out_channels=self.channel, kernel_size=self.kernel_size,stride=1, padding=self.padding, bias=False)
        nn.init.xavier_uniform_(self.conv_v2.weight.data)
        self.net_z1 = Prediction(num_channels=2 * self.channel, filters=self.num_filters)
        self.net_z2 = Prediction(num_channels=2 * self.channel, filters=self.num_filters)
        self.conv_x = nn.Conv2d(in_channels=self.num_filters, out_channels=self.channel, kernel_size=self.kernel_size,stride=1, padding=self.padding, bias=False)
        nn.init.xavier_uniform_(self.conv_x.weight.data)
        self.conv_y = nn.Conv2d(in_channels=self.num_filters, out_channels=self.channel, kernel_size=self.kernel_size,stride=1, padding=self.padding, bias=False)
        nn.init.xavier_uniform_(self.conv_y.weight.data)
        self.decoder1 = decoder(filters=self.num_filters, channel=self.channel)
        self.decoder2 = decoder(filters=self.num_filters, channel=self.channel)

    def forward(self, x, y):
        u = self.net_u1(x)
        v = self.net_v1(y)

        p_x = x - self.conv_u1(u)
        p_y = y - self.conv_v1(v)
        p_xy = torch.cat((p_x, p_y), dim=1)

        z1 = self.net_z1(p_xy)
        x2 = self.conv_x(z1)
        y2 = self.conv_y(z1)
        hat_x = x - x2
        hat_y = y - y2

        u2 = self.net_u2(hat_x)
        v2 = self.net_v2(hat_y)

        p_x2 = x - self.conv_u2(u2)
        p_y2 = y - self.conv_v2(v2)
        p_xy2 = torch.cat((p_x2, p_y2), dim=1)

        z = self.net_z2(p_xy2)
        rec_x, ux, cx = self.decoder1(u2, z)
        rec_y, uy, cy = self.decoder2(v2, z)
        return rec_x, rec_y, ux, cx, uy, cy, z
