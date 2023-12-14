import torch
import torch.nn as nn
import torch.nn.functional as F
from compressai.layers import GDN, MaskedConv2d
from compressai.layers import (
    AttentionBlock,
    ResidualBlock,
    ResidualBlockUpsample,
    ResidualBlockWithStride,
    conv3x3,
    subpel_conv3x3,
)
from compressai.models.utils import conv, deconv
from compressai.models import CompressionModel
from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from .entropy_models import GaussianMixtureConditional
from compressai.ans import BufferedRansEncoder, RansDecoder
from .myAGNet import AGNet

class FEncoder(nn.Module):
    def __init__(self, in_channels=3, num_channels=64):
        super().__init__()
        self.conv1 = conv(in_channels=in_channels, out_channels=num_channels, kernel_size=3, stride=1)
        self.gdn1 = GDN(num_channels)
        self.conv2 = conv(in_channels=num_channels, out_channels=num_channels, kernel_size=3, stride=1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.gdn1(x)
        x = self.conv2(x)
        return x


class FDecoder(nn.Module):
    def __init__(self, num_channels=64, out_channels=3):
        super().__init__()
        self.deconv1 = deconv(in_channels=num_channels, out_channels=num_channels, kernel_size=3, stride=1)
        self.igdn1 = GDN(num_channels, inverse=True)
        self.deconv2 = deconv(in_channels=num_channels, out_channels=out_channels, kernel_size=3, stride=1)

    def forward(self, x):
        x = self.deconv1(x)
        x = self.igdn1(x)
        x = self.deconv2(x)
        return x


class Encoder(nn.Module):
    # 注意，这里写代码把preconv放外面吧
    def __init__(self, in_channels, N):
        super().__init__()
        self.g_a = nn.Sequential(
            ResidualBlockWithStride(in_channels, N, stride=2),
            ResidualBlock(N, N),
            ResidualBlockWithStride(N, N, stride=2),
            AttentionBlock(N),
            ResidualBlock(N, N),
            ResidualBlockWithStride(N, N, stride=2),
            ResidualBlock(N, N),
            conv3x3(N, N, stride=2),
            AttentionBlock(N),
        )

    def forward(self, f):
        y = self.g_a(f)
        return y


class Decoder(nn.Module):
    # 同样要记得在写最终网络时在后面加上concat和igdn、conv
    def __init__(self, out_channels, N):
        super().__init__()
        self.g_s = nn.Sequential(
            AttentionBlock(N),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            AttentionBlock(N),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            subpel_conv3x3(N, out_channels, 2),
        )

    def forward(self, y_hat):
        f_hat = self.g_s(y_hat)
        return f_hat


class HyperEncoder(nn.Module):
    # based on cheng2020-attn
    def __init__(self, N):
        super().__init__()
        self.h_a = nn.Sequential(
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N, stride=2),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N, stride=2),
        )

    def forward(self, y):
        z = self.h_a(y)
        return z


class HyperDecoder(nn.Module):
    def __init__(self, N):
        super().__init__()
        self.h_s = nn.Sequential(
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            subpel_conv3x3(N, N, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N * 3 // 2),
            nn.LeakyReLU(inplace=True),
            subpel_conv3x3(N * 3 // 2, N * 3 // 2, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(N * 3 // 2, N * 2),
        )

    def forward(self, z_hat):
        params = self.h_s(z_hat)
        return params


class GMMPrediction(nn.Module):
    def __init__(self, M, K, time_M=4):  # K表示GMM对应正态分布个数
        super().__init__()
        self.M = M
        self.K = K

        # 已经同分辨率，不需要上采样
        self.gmm_sigma = nn.Sequential(
            conv(in_channels=time_M * M, out_channels=6 * M, kernel_size=1, stride=1),
            nn.ReLU(inplace=True),
            conv(in_channels=6 * M, out_channels=4 * M, kernel_size=1, stride=1),
            nn.ReLU(inplace=True),
            conv(in_channels=4 * M, out_channels=(M * K), kernel_size=1, stride=1),
            nn.ReLU(inplace=True),
        )

        self.gmm_means = nn.Sequential(
            conv(in_channels=time_M * M, out_channels=6 * M, kernel_size=1, stride=1),
            nn.LeakyReLU(inplace=True),
            deconv(in_channels=6 * M, out_channels=4 * M, kernel_size=1, stride=1),
            nn.LeakyReLU(inplace=True),
            conv(in_channels=4 * M, out_channels=(M * K), kernel_size=1, stride=1),
        )

        self.gmm_weights = nn.Sequential(
            conv(in_channels=time_M * M, out_channels=6 * M, kernel_size=1, stride=1),
            nn.LeakyReLU(inplace=True),
            conv(in_channels=6 * M, out_channels=(M * K), kernel_size=1, stride=1),
            nn.LeakyReLU(inplace=True),
            conv(in_channels=(M * K), out_channels=(M * K), kernel_size=1, stride=1),
            # 出去后要接一个softmax层，表示概率！！
        )

    def forward(self, params):
        self.sigma = self.gmm_sigma(params)
        self.means = self.gmm_means(params)

        temp = torch.reshape(self.gmm_weights(params),
                             (-1, self.K, self.M, params.shape[-2], params.shape[-1]))  # 方便后续reshape合并时同一个M的数据相邻成组

        temp = nn.functional.softmax(temp, dim=-4)  # 每个Mixture进行一次归一
        self.weights = torch.reshape(temp, (-1, self.M * self.K, params.shape[-2], params.shape[-1]))

        return self.sigma, self.means, self.weights


class GaussianEntropyParameters(nn.Module):
    def __init__(self, M, time_M=4):
        super().__init__()
        self.entropy_parameters = nn.Sequential(
            nn.Conv2d(M * time_M, M * 10 // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(M * 10 // 3, M * 8 // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(M * 8 // 3, M * 6 // 3, 1),
        )

    def forward(self, params):
        return self.entropy_parameters(params)



class MMComressionModel(CompressionModel):
    def __init__(self, f_channels=64, N=192, M=192, **kwargs):
        super().__init__(**kwargs)
        self.N = int(N)
        self.M = int(M)
        self.fencoder = FEncoder(in_channels=3, num_channels=f_channels)

        self.agnet = AGNet(num_channels=f_channels)

        self.pre_conv1 = nn.Sequential(
            nn.Conv2d(in_channels=2 * f_channels, out_channels=f_channels, kernel_size=3, stride=1),
            GDN(in_channels=f_channels)
        )
        self.pre_conv2 = nn.Sequential(
            nn.Conv2d(in_channels=2 * f_channels, out_channels=f_channels, kernel_size=3, stride=1),
            GDN(in_channels=f_channels)
        )

        self.g_a_1 = Encoder(in_channels=f_channels, N=N, M=M)
        self.g_a_2 = Encoder(in_channels=f_channels, N=N, M=M)
        self.g_a_3 = Encoder(in_channels=f_channels, N=N, M=M)

        self.gc1 = GaussianConditional(None)
        self.gc2 = GaussianConditional(None)
        self.gc3 = GaussianConditional(None)

        self.h_a_1 = HyperEncoder(N=N, M=M)
        self.h_a_2 = HyperEncoder(N=N, M=M)
        self.h_a_3 = HyperEncoder(N=N, M=M)

        self.entropy_bottleneck1 = EntropyBottleneck(N)
        self.entropy_bottleneck2 = EntropyBottleneck(N)
        self.entropy_bottleneck3 = EntropyBottleneck(N)

        self.context_prediction1 = MaskedConv2d(M, 2 * M, kernel_size=5, padding=2, stride=1)
        self.context_prediction2 = MaskedConv2d(M, 2 * M, kernel_size=5, padding=2, stride=1)
        self.context_prediction3 = MaskedConv2d(M, 2 * M, kernel_size=5, padding=2, stride=1)

        self.h_s_1 = HyperDecoder(N=N, M=M)
        self.h_s_2 = HyperDecoder(N=N, M=M)
        self.h_s_3 = HyperDecoder(N=N, M=M)

        self.param_prediction1 = GMMPrediction(M=M, K=K, time_M=5)
        self.param_prediction2 = GMMPrediction(M=M, K=K, time_M=5)
        self.param_prediction3 = GMMPrediction(M=M, K=K, time_M=4)

        self.g_s_1 = Decoder(out_channels=f_channels, N=N, M=M)
        self.g_s_2 = Decoder(out_channels=f_channels, N=N, M=M)
        self.g_s_3 = Decoder(out_channels=f_channels, N=N, M=M)

        self.aft_igdn1 = GDN(in_channels=f_channels, inverse=True)
        self.aft_conv1 = nn.Conv2d(in_channels=2 * f_channels, out_channels=f_channels, kernel_size=3, stride=1, padding=1)
        self.aft_igdn2 = GDN(in_channels=f_channels, inverse=True)
        self.aft_conv2 = nn.Conv2d(in_channels=2 * f_channels, out_channels=f_channels, kernel_size=3, stride=1, padding=1)

        self.fdecoder = FDecoder(num_channels=f_channels, out_channels=3)

    def forward(self, x1, x2):
        f1 = self.fencoder(x1)  # fencoder 共享参数
        f2 = self.fencoder(x2)
        _, _, fc = self.agnet(f1, f2)

        f1u = self.pre_conv1(torch.cat([f1, fc], dim=1))
        f2u = self.pre_conv2(torch.cat([f2, fc], dim=1))

        y1 = self.g_a_1(f1u)
        y2 = self.g_a_2(f2u)
        y3 = self.g_a_3(fc)

        z1 = self.h_a_1(y1)
        z2 = self.h_a_2(y2)
        z3 = self.h_a_3(y3)

        z3_hat, z3_likelihoods = self.entropy_bottleneck3(z3)
        params3 = self.h_s_3(z3_hat)
        y3_hat = self.gmm3.quantize(y3, "noise" if self.training else "dequantize")
        ctx_params3 = self.context_prediction3(y3_hat)
        gmm_params3 = self.param_prediction3(torch.cat([params3, ctx_params3], dim=1))
        y3_hat, y3_likelihoods = self.gmm3(inputs=y3, scales=gmm_params3[0], means=gmm_params3[1],
                                           weights=gmm_params3[2])

        z1_hat, z1_likelihoods = self.entropy_bottleneck1(z1)
        params1 = self.h_s_1(z1_hat)
        y1_hat = self.gmm1.quantize(y1, "noise" if self.training else "dequantize")
        ctx_params1 = self.context_prediction1(y1_hat)
        gmm_params1 = self.param_prediction1(torch.cat([params1, ctx_params1, y3_hat], dim=1))
        y1_hat, y1_likelihoods = self.gmm1(inputs=y1, scales=gmm_params1[0], means=gmm_params1[1],
                                           weights=gmm_params1[2])

        z2_hat, z2_likelihoods = self.entropy_bottleneck2(z2)
        params2 = self.h_s_2(z2_hat)
        y2_hat = self.gmm2.quantize(y2, "noise" if self.training else "dequantize")
        ctx_params2 = self.context_prediction2(y2_hat)
        gmm_params2 = self.param_prediction2(torch.cat([params2, ctx_params2, y3_hat], dim=1))
        y2_hat, y2_likelihoods = self.gmm2(inputs=y2, scales=gmm_params2[0], means=gmm_params2[1],
                                           weights=gmm_params2[2])

        f1u_hat = self.g_s_1(y1_hat)
        f2u_hat = self.g_s_2(y2_hat)
        fc_hat = self.g_s_3(y3_hat)

        f1u_hat = self.aft_igdn1(f1u_hat)
        f1_hat = self.aft_conv1(torch.cat([f1u_hat, fc_hat], dim=1))
        f2u_hat = self.aft_igdn2(f2u_hat)
        f2_hat = self.aft_conv2(torch.cat([f2u_hat, fc_hat], dim=1))

        x1_hat = self.fdecoder(f1_hat)
        x2_hat = self.fdecoder(f2_hat)

        return {
            'x1_hat': x1_hat,
            'x2_hat': x2_hat,
            'likelihoods': {
                'y1': y1_likelihoods,
                'y2': y2_likelihoods,
                'y3': y3_likelihoods,
                'z1': z1_likelihoods,
                'z2': z2_likelihoods,
                'z3': z3_likelihoods,
            }
        }

    # def comperss(self, x1, x2):
    #     f1 = self.fencoder1(x1)  # fencoder 共享参数
    #     f2 = self.fencoder2(x2)
    #     _, _, fc = self.agnet(f1, f2)
    #
    #     f1u = self.pre_conv1(torch.cat([f1, fc], dim=1))
    #     f2u = self.pre_conv2(torch.cat([f2, fc], dim=1))
    #
    #     y1 = self.g_a_1(f1u)
    #     y2 = self.g_a_2(f2u)
    #     y3 = self.g_a_3(fc)
    #
    #     z1 = self.h_a_1(y1)
    #     z2 = self.h_a_2(y2)
    #     z3 = self.h_a_3(y3)
    #
    #     z3_strings = self.entropy_bottleneck3.compress(z3)
    #     z3_hat = self.entropy_bottleneck3.decompress(z3_strings, z3.shape[-2:])
    #     params3 = self.h_s_3(z3_hat)
    #
    # def _compress_ar(self, y_hat, params, height, width, kernel_size, padding, b=3, y3_hat=None):
    #     # 用b来挑选分支
    #     cdf = eval(f"self.gmm{b}.quantized_cdf").tolist()
    #     cdf_lengths = eval(f"self.gmm{b}.cdf_length").tolist()
    #     offsets = eval(f"self.gmm{b}.offset").tolist()
    #
    #     encoder = BufferedRansEncoder()
    #     symbols_list = []
    #     indexes_list = []
    #
    #     masked_weight = eval(f"self.context_prediction{b}").weight * eval(f"self.context_prediction{b}").mask
    #     for h in range(height):
    #         for w in range(width):
    #             y_crop = y_hat[:, :, h: h + kernel_size, w: w + kernel_size]
    #             ctx_p = F.conv2d(
    #                 y_crop,
    #                 masked_weight,
    #                 bias=eval(f"self.context_prediction{b}").bias,
    #             )
    #             p = params[:, :, h: h + 1, w: w + 1]
    #             gmm_input = torch.cat([p, ctx_p], dim=1)
    #             if y3_hat:
    #                 y3_p = y3_hat[:, :, h: h + 1, w: w + 1]
    #                 gmm_input = torch.cat([p, ctx_p, y3_p], dim=1)
    #             gmm_params = eval(f"self.param_prediction{b}")(gmm_input)
    #             gmm_params = gmm_params.squeeze(3).squeeze(2)
    #             scales, means, weights = gmm_params[0], gmm_params[1], gmm_params[2]
    #             pmf = None



if __name__ == "__main__":
    from thop import profile, clever_format

    net = MMComressionModel()
    input1 = torch.randn(1, 3, 256, 256)
    input2 = torch.randn(1, 3, 256, 256)
    # outnet = net(input1, input2)
    flops, params = profile(net, (input1, input2))
    flops, params = clever_format([flops, params], '%.3f')
    print(f"FLOPs: {flops}, Parameters: {params}")
