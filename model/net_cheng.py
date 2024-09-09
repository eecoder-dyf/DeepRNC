import torch
from compressai.models import Cheng2020Attention, CompressionModel
from .restormer import RestoreNet, OverlapPatchEmbed
from compressai.zoo import cheng2020_attn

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
    


