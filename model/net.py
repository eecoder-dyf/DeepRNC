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
from .cunet_plus import CUNet_plus
from .restormer import RestoreNet, OverlapPatchEmbed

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
        sigma = self.gmm_sigma(params)
        means = self.gmm_means(params)

        temp = torch.reshape(self.gmm_weights(params),
                             (-1, self.K, self.M, params.shape[-2], params.shape[-1]))  # 方便后续reshape合并时同一个M的数据相邻成组

        temp = nn.functional.softmax(temp, dim=-4)  # 每个Mixture进行一次归一
        weights = torch.reshape(temp, (-1, self.M * self.K, params.shape[-2], params.shape[-1]))

        return sigma, means, weights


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

def rgb_to_grayscale(image):
    # 定义转换权重
    weights = torch.tensor([0.299, 0.587, 0.114], dtype=image.dtype, device=image.device)
    
    # 计算加权平均值
    grayscale_image = torch.tensordot(image, weights, dims=([1], [0]))
    
    # 添加单通道维度
    grayscale_image = grayscale_image.unsqueeze(1)
    
    return grayscale_image


class MMComressionModel(CompressionModel):
    def __init__(self, f_channels=3, N=192, **kwargs):
        super().__init__(**kwargs)
        self.N = int(N)
        M = self.N
        self.M = int(M)

        self.agnet = CUNet_plus(num_channels=1, num_filters=f_channels)

        self.g_a_1 = Encoder(in_channels=3, N=N)
        self.g_a_2 = Encoder(in_channels=3, N=N)
        self.g_a_3 = Encoder(in_channels=f_channels, N=N)

        self.gc1 = GaussianConditional(None)
        self.gc2 = GaussianConditional(None)
        self.gc3 = GaussianConditional(None)

        self.h_a_1 = HyperEncoder(N=N)
        self.h_a_2 = HyperEncoder(N=N)
        self.h_a_3 = HyperEncoder(N=N)

        self.entropy_bottleneck1 = EntropyBottleneck(N)
        self.entropy_bottleneck2 = EntropyBottleneck(N)
        self.entropy_bottleneck3 = EntropyBottleneck(N)

        self.context_prediction1 = MaskedConv2d(M, 2 * M, kernel_size=5, padding=2, stride=1)
        self.context_prediction2 = MaskedConv2d(M, 2 * M, kernel_size=5, padding=2, stride=1)
        self.context_prediction3 = MaskedConv2d(M, 2 * M, kernel_size=5, padding=2, stride=1)

        self.h_s_1 = HyperDecoder(N=N)
        self.h_s_2 = HyperDecoder(N=N)
        self.h_s_3 = HyperDecoder(N=N)

        self.param_prediction1 = GaussianEntropyParameters(M=M, time_M=5)
        self.param_prediction2 = GaussianEntropyParameters(M=M, time_M=5)
        self.param_prediction3 = GaussianEntropyParameters(M=M, time_M=4)

        self.g_s_1 = Decoder(out_channels=3, N=N)
        self.g_s_2 = Decoder(out_channels=3, N=N)
        self.g_s_3 = Decoder(out_channels=f_channels, N=N)

        self.aft_conv_3_1 = nn.Conv2d(in_channels=f_channels, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.aft_conv_3_2 = nn.Conv2d(in_channels=f_channels, out_channels=3, kernel_size=3, stride=1, padding=1)

        # self.aft_conv1 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=3, stride=1, padding=1)
        # self.aft_conv2 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=3, stride=1, padding=1)

    @classmethod
    def from_state_dict(cls, state_dict):
        """Return a new model instance from `state_dict`."""
        N = state_dict["g_a_1.g_a.0.conv1.weight"].size(0)
        f_channels = state_dict["g_a_3.g_a.0.conv1.weight"].size(0)
        net = cls(f_channels, N)
        net.load_state_dict(state_dict)
        return net

    @property
    def downsampling_factor(self) -> int:
        return 2 ** (4 + 2)

    def forward(self, x1, x2):
        # f1 = self.fencoder(x1)  # fencoder 共享参数
        # f2 = self.fencoder(x2)
        f1, f2 = rgb_to_grayscale(x1), rgb_to_grayscale(x2)
        _, _, _, f1c, _, f2c, fc = self.agnet(f1, f2)
        f1 = x1 - f1c
        f2 = x2 - f2c

        # self.fc_3 = fc_3
        # self.f1u = f1u
        # self.f2u = f2u

        y1 = self.g_a_1(f1)
        y2 = self.g_a_2(f2)
        y3 = self.g_a_3(fc)

        z1 = self.h_a_1(y1)
        z2 = self.h_a_2(y2)
        z3 = self.h_a_3(y3)

        z3_hat, z3_likelihoods = self.entropy_bottleneck3(z3)
        params3 = self.h_s_3(z3_hat)
        y3_hat = self.gc3.quantize(y3, "noise" if self.training else "dequantize")
        ctx_params3 = self.context_prediction3(y3_hat)
        gc_params3 = self.param_prediction3(torch.cat([params3, ctx_params3], dim=1))
        scales_hat3, means_hat3 = gc_params3.chunk(2, 1)
        _, y3_likelihoods = self.gc3(y3, scales_hat3, means=means_hat3)

        z1_hat, z1_likelihoods = self.entropy_bottleneck1(z1)
        params1 = self.h_s_1(z1_hat)
        y1_hat = self.gc1.quantize(y1, "noise" if self.training else "dequantize")
        ctx_params1 = self.context_prediction1(y1_hat)
        gc_params1 = self.param_prediction1(torch.cat([params1, ctx_params1, y3_hat], dim=1))
        scales_hat1, means_hat1 = gc_params1.chunk(2, 1)
        _, y1_likelihoods = self.gc1(y1, scales_hat1, means=means_hat1)

        z2_hat, z2_likelihoods = self.entropy_bottleneck2(z2)
        params2 = self.h_s_2(z2_hat)
        y2_hat = self.gc2.quantize(y2, "noise" if self.training else "dequantize")
        ctx_params2 = self.context_prediction2(y2_hat)
        gc_params2 = self.param_prediction2(torch.cat([params2, ctx_params2, y3_hat], dim=1))
        scales_hat2, means_hat2 = gc_params2.chunk(2, 1)
        _, y2_likelihoods = self.gc2(y2, scales_hat2, means=means_hat2)

        f1u_hat = self.g_s_1(y1_hat)
        f2u_hat = self.g_s_2(y2_hat)
        fc_hat = self.g_s_3(y3_hat)

        f1c_hat = self.aft_conv_3_1(fc_hat)
        f2c_hat = self.aft_conv_3_2(fc_hat)
        
        # f1_hat, f2_hat = torch.cat([f1u_hat, f1c_hat], dim=1), torch.cat([f2u_hat, f2c_hat], dim=1)
        # x1_hat, x2_hat = self.aft_conv1(f1_hat), self.aft_conv2(f2_hat) 
        x1_hat, x2_hat = f1c_hat + f1u_hat, f2c_hat + f2u_hat

        self.x1u = f1
        self.x2u = f2
        self.x1c = f1c
        self.x2c = f2c
        self.x1u_h = f1u_hat
        self.x2u_h = f2u_hat
        self.x1c_h = f1c_hat
        self.x2c_h = f2c_hat

        return {
            'x1_hat': x1_hat,
            'x2_hat': x2_hat,
            # 'f1_hat': f1_hat,
            # 'f2_hat': f2_hat,
            'likelihoods': {
                'y1': y1_likelihoods,
                'y2': y2_likelihoods,
                'y3': y3_likelihoods,
                'z1': z1_likelihoods,
                'z2': z2_likelihoods,
                'z3': z3_likelihoods,
            }
        }   

    def compress(self, x1, x2):
        # f1 = self.fencoder(x1)  # fencoder 共享参数
        # f2 = self.fencoder(x2)
        f1, f2 = x1, x2
        _, _, fc = self.agnet(f1, f2)
        fc_3 = self.pre_convu(fc)

        f1u = self.pre_conv1(torch.cat([f1, fc_3], dim=1))
        f2u = self.pre_conv2(torch.cat([f2, fc_3], dim=1))

        y1 = self.g_a_1(f1u)
        y2 = self.g_a_2(f2u)
        y3 = self.g_a_3(fc_3)

        z1 = self.h_a_1(y1)
        z2 = self.h_a_2(y2)
        z3 = self.h_a_3(y3)

        z3_strings = self.entropy_bottleneck3.compress(z3)
        z3_hat = self.entropy_bottleneck3.decompress(z3_strings, z3.size()[-2:])
        params3 = self.h_s_3(z3_hat)

        z1_strings = self.entropy_bottleneck1.compress(z1)
        z1_hat = self.entropy_bottleneck1.decompress(z1_strings, z1.size()[-2:])
        params1 = self.h_s_1(z1_hat)

        z2_strings = self.entropy_bottleneck2.compress(z2)
        z2_hat = self.entropy_bottleneck2.decompress(z2_strings, z2.size()[-2:])
        params2 = self.h_s_2(z2_hat)

        s = 4  # scaling factor between z and y
        kernel_size = 5  # context prediction kernel size
        padding = (kernel_size - 1) // 2

        y_height = z3_hat.size(2) * s
        y_width = z3_hat.size(3) * s

        y1_hat = F.pad(y1, (padding, padding, padding, padding))
        y2_hat = F.pad(y2, (padding, padding, padding, padding))
        y3_hat = F.pad(y3, (padding, padding, padding, padding))

        y1_strings, y2_strings, y3_strings = [], [], []
        for i in range(y1.size(0)):
            string3 = self._compress_ar(y3_hat[i:i+1], params3[i:i+1], y_height, y_width, kernel_size, padding)
            y3_strings.append(string3)
        

        for i in range(y1.size(0)):
            string1 = self._compress_ar(y1_hat[i:i+1], params1[i:i+1], y_height, y_width, kernel_size, padding, y3_hat=y3_hat[i:i+1], branch=1)
            string2 = self._compress_ar(y2_hat[i:i+1], params2[i:i+1], y_height, y_width, kernel_size, padding, y3_hat=y3_hat[i:i+1], branch=1)
            y1_strings.append(string1)
            y2_strings.append(string2)

        return {"strings": [y1_strings, z1_strings, y2_strings, z2_strings, y3_strings, z3_strings], "shape": z1.size()[-2:]}

    def _compress_ar(self, y_hat, params, height, width, kernel_size, padding, y3_hat=None, branch=3):
        cdf = eval(f"self.gc{branch}.quantized_cdf.tolist()")
        cdf_lengths = eval(f"self.gc{branch}.cdf_length.tolist()")
        offsets = eval(f"self.gc{branch}.offset.tolist()")

        encoder = BufferedRansEncoder()
        symbols_list = []
        indexes_list = []

        # Warning, this is slow...
        # TODO: profile the calls to the bindings...
        masked_weight = eval(f"self.context_prediction{branch}.weight") * eval(f"self.context_prediction{branch}.mask")
        for h in range(height):
            for w in range(width):
                y_crop = y_hat[:, :, h : h + kernel_size, w : w + kernel_size]
                ctx_p = F.conv2d(
                    y_crop,
                    masked_weight,
                    bias=eval(f"self.context_prediction{branch}.bias"),
                )
                # 1x1 conv for the entropy parameters prediction network, so
                # we only keep the elements in the "center"
                p = params[:, :, h : h + 1, w : w + 1]
                if branch == 3:
                    gaussian_params = self.param_prediction3(torch.cat((p, ctx_p), dim=1))
                else:
                    y3_crop = y3_hat[:, :, h + padding : h + padding + 1, w + padding : w + padding + 1]
                    gaussian_params = eval(f"self.param_prediction{branch}")(torch.cat((p, ctx_p, y3_crop), dim=1))
                gaussian_params = gaussian_params.squeeze(3).squeeze(2)
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                indexes = eval(f"self.gc{branch}").build_indexes(scales_hat)

                y_crop = y_crop[:, :, padding, padding]
                y_q = eval(f"self.gc{branch}").quantize(y_crop, "symbols", means_hat)
                y_hat[:, :, h + padding, w + padding] = y_q + means_hat

                symbols_list.extend(y_q.squeeze().tolist())
                indexes_list.extend(indexes.squeeze().tolist())

        encoder.encode_with_indexes(
            symbols_list, indexes_list, cdf, cdf_lengths, offsets
        )

        string = encoder.flush()
        return string

    def decompress(self, strings, shape):
        assert isinstance(strings, list) and len(strings) == 6
        z3_hat = self.entropy_bottleneck3.decompress(strings[5], shape)
        params3 = self.h_s_3(z3_hat)

        z1_hat = self.entropy_bottleneck1.decompress(strings[1], shape)
        params1 = self.h_s_1(z1_hat)

        z2_hat = self.entropy_bottleneck2.decompress(strings[3], shape)
        params2 = self.h_s_2(z2_hat)

        s = 4  # scaling factor between z and y
        kernel_size = 5  # context prediction kernel size
        padding = (kernel_size - 1) // 2

        y_height = z3_hat.size(2) * s
        y_width = z3_hat.size(3) * s

        y3_hat = torch.zeros(
            (z3_hat.size(0), self.M, y_height + 2 * padding, y_width + 2 * padding),
            device=z3_hat.device,
        )

        y1_hat = torch.zeros(
            (z1_hat.size(0), self.M, y_height + 2 * padding, y_width + 2 * padding),
            device=z1_hat.device,
        )

        y2_hat = torch.zeros(
            (z2_hat.size(0), self.M, y_height + 2 * padding, y_width + 2 * padding),
            device=z2_hat.device,
        )

        for i, y_string in enumerate(strings[4]):
            self._decompress_ar(y_string, y3_hat[i : i + 1], params3[i : i + 1], y_height, y_width, kernel_size, padding)

        for i, y_string in enumerate(strings[0]):
            self._decompress_ar(y_string, y1_hat[i : i + 1], params1[i : i + 1], y_height, y_width, kernel_size, padding, y3_hat=y3_hat, branch=1)

        for i, y_string in enumerate(strings[2]):
            self._decompress_ar(y_string, y2_hat[i : i + 1], params2[i : i + 1], y_height, y_width, kernel_size, padding, y3_hat=y3_hat, branch=2)

        y1_hat = F.pad(y1_hat, (-padding, -padding, -padding, -padding))
        y2_hat = F.pad(y2_hat, (-padding, -padding, -padding, -padding))
        y3_hat = F.pad(y3_hat, (-padding, -padding, -padding, -padding))

        f1u_hat = self.g_s_1(y1_hat)
        f2u_hat = self.g_s_2(y2_hat)
        fc_hat = self.g_s_3(y3_hat)

        f1u_hat = self.aft_igdn1(f1u_hat)
        f1_hat = self.aft_conv1(torch.cat([f1u_hat, fc_hat], dim=1))
        f2u_hat = self.aft_igdn2(f2u_hat)
        f2_hat = self.aft_conv2(torch.cat([f2u_hat, fc_hat], dim=1))

        # x1_hat = self.fdecoder(f1_hat)
        # x2_hat = self.fdecoder(f2_hat)
        x1_hat, x2_hat = f1_hat, f2_hat

        return {
            "x1_hat" : x1_hat,
            "x2_hat" : x2_hat,
        }


    def _decompress_ar(self, y_string, y_hat, params, height, width, kernel_size, padding, y3_hat=None, branch=3):
        cdf = eval(f"self.gc{branch}.quantized_cdf.tolist()")
        cdf_lengths = eval(f"self.gc{branch}.cdf_length.tolist()")
        offsets = eval(f"self.gc{branch}.offset.tolist()")

        decoder = RansDecoder()
        decoder.set_stream(y_string)

        for h in range(height):
            for w in range(width):
                # only perform the 5x5 convolution on a cropped tensor
                # centered in (h, w)
                y_crop = y_hat[:, :, h : h + kernel_size, w : w + kernel_size]
                ctx_p = F.conv2d(
                    y_crop,
                    eval(f"self.context_prediction{branch}.weight"),
                    bias=eval(f"self.context_prediction{branch}.bias"),
                )
                # 1x1 conv for the entropy parameters prediction network, so
                # we only keep the elements in the "center"
                p = params[:, :, h : h + 1, w : w + 1]
                if branch == 3:
                    gaussian_params = self.param_prediction3(torch.cat((p, ctx_p), dim=1))
                else:
                    y3_crop = y3_hat[:, :, h + padding : h + padding + 1, w + padding : w + padding + 1]
                    gaussian_params = eval(f"self.param_prediction{branch}")(torch.cat((p, ctx_p, y3_crop), dim=1))

                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                indexes = eval(f"self.gc{branch}.build_indexes")(scales_hat)
                rv = decoder.decode_stream(
                    indexes.squeeze().tolist(), cdf, cdf_lengths, offsets
                )
                rv = torch.Tensor(rv).reshape(1, -1, 1, 1)
                rv = eval(f"self.gc{branch}.dequantize")(rv, means_hat)

                hp = h + padding
                wp = w + padding
                y_hat[:, :, hp : hp + 1, wp : wp + 1] = rv

class MMCompressionWithEnhance(CompressionModel):
    def __init__(self, f_channels=3, N=192, **kwargs):
        super().__init__(**kwargs)
        self.Compression = MMComressionModel(f_channels, N)
        self.Enhancement = RestoreNet(inp_channels=3, out_channels=3)

    def forward(self, x1, x2):
        compressed = self.Compression(x1, x2)
        self.x1u = self.Compression.x1u
        self.x2u = self.Compression.x2u
        self.x1c = self.Compression.x1c
        self.x2c = self.Compression.x2c
        self.x1u_h = self.Compression.x1u_h
        self.x2u_h = self.Compression.x2u_h
        self.x1c_h = self.Compression.x1c_h
        self.x2c_h = self.Compression.x2c_h
        enhanced = self.Enhancement(compressed['x1_hat'], compressed['x2_hat'])
        x1_hat = enhanced['x1_hat']
        x2_hat = enhanced['x2_hat']
        return {
            'x1_hat': x1_hat,
            'x2_hat': x2_hat,
            'likelihoods': compressed['likelihoods'],
        }
    
    def compress(self, x1, x2):
        return self.Compression.compress(x1, x2)
    
    def decompress(self, strings, shape):
        compressed = self.Compression.decompress(strings, shape)
        enhanced = self.Enhancement(compressed['x1_hat'], compressed['x2_hat'])
        return {
            'x1_hat': enhanced['x1_hat'],
            'x2_hat': enhanced['x2_hat'],
        }
    
if __name__ == "__main__":
    from thop import profile, clever_format

    net = MMComressionModel()
    input1 = torch.randn(1, 3, 256, 256)
    input2 = torch.randn(1, 3, 256, 256)
    # outnet = net(input1, input2)
    flops, params = profile(net, (input1, input2))
    flops, params = clever_format([flops, params], '%.3f')
    print(f"FLOPs: {flops}, Parameters: {params}")
