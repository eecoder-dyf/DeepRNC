import torch
from compressai.models import Cheng2020Attention, CompressionModel
from .restormer import RestoreNet, OverlapPatchEmbed
from compressai.zoo import cheng2020_attn, bmshj2018_factorized
from .cunet_plus import CUNet_plus

class MMCompressionWithEnhance(CompressionModel):
    def __init__(self, N=192, pretrained=False):
        super().__init__()
        self.compress1 = cheng2020_attn(quality=6, pretrained=pretrained)
        self.compress2 = cheng2020_attn(quality=6, pretrained=pretrained)
        self.Enhancement = RestoreNet(inp_channels=3, out_channels=3)
    
    def forward(self, x1, x2):
        x1_compress = self.compress1(x1)
        x2_compress = self.compress2(x2)
        enhanced = self.Enhancement(x1_compress['x_hat'], x2_compress['x_hat'])
        x1_hat = x1_compress['x_hat'] + enhanced['x1_hat']
        x2_hat = x2_compress['x_hat'] + enhanced['x2_hat']
        
        return {
            'x1_hat': x1_hat,
            'x2_hat': x2_hat,
            'likelihoods' : {
                'y1': x1_compress['likelihoods']['y'],
                'y2': x2_compress['likelihoods']['y'],
                'z1': x1_compress['likelihoods']['z'],
                'z2': x2_compress['likelihoods']['z'],
            },
        }

class AGNetCompression(CompressionModel):
    def __init__(self, quality=8, pretrained=False):
        super().__init__()
        self.agnet = CUNet_plus(num_channels=3, num_filters=64)
        self.compressx_u = bmshj2018_factorized(quality=quality, pretrained=pretrained)
        self.compressy_u = bmshj2018_factorized(quality=quality, pretrained=pretrained)
        self.compressx_v = bmshj2018_factorized(quality=quality, pretrained=pretrained)
        self.compressy_v = bmshj2018_factorized(quality=quality, pretrained=pretrained)

    def forward(self, x1, x2):
        # x1 = x1 + torch.randn_like(x1) * 0.02
        # x2 = x2 + torch.randn_like(x2) * 0.02
        _, _, x1_u, x1_c, x2_u, x2_c, _ = self.agnet(x1, x2)
        x1u_compress = self.compressx_u(x1_u)
        x2u_compress = self.compressy_u(x2_u)
        x1c_compress = self.compressx_v(x1_c)
        x2c_compress = self.compressy_v(x2_c)
        x1_hat = x1u_compress['x_hat'] + x1c_compress['x_hat']
        x2_hat = x2u_compress['x_hat'] + x2c_compress['x_hat']
        self.x1u = x1u_compress['x_hat']
        self.x2u = x2u_compress['x_hat']
        self.x1c = x1c_compress['x_hat']
        self.x2c = x2c_compress['x_hat']

        return {
            'x1_hat': x1_hat,
            'x2_hat': x2_hat,
            'likelihoods' : {
                'y1u': x1u_compress['likelihoods']['y'],
                'y2u': x2u_compress['likelihoods']['y'],
                'y1c': x1c_compress['likelihoods']['y'],
                'y2c': x2c_compress['likelihoods']['y'],
            },
        }