import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Callable, List, Optional, Tuple, Union
from torch import Tensor
from compressai.entropy_models import EntropyModel, GaussianConditional


class GaussianMixtureConditional(GaussianConditional):
    def __init__(
            self,
            scale_table: Optional[Union[List, Tuple]],
            *args: Any,
            scale_bound: float = 0.11,
            tail_mass: float = 1e-9,
            K,
            **kwargs: Any,
    ):
        super().__init__(scale_table, *args, scale_bound=scale_bound, tail_mass=tail_mass, **kwargs)
        self.K = K

    def _likelihood(
            self, inputs: Tensor, scales: Tensor, means: Optional[Tensor] = None, weights: Optional[Tensor] = None
    ) -> Tensor:
        likelihood = None
        # 获取M
        M = inputs.size()[1]  # 通道数  除了inputs，另外三个的通道数均为M*K!!

        # add_k  = 0
        for k in range(self.K):
            half = float(0.5)

            values = inputs - means[:, (M * k):((k + 1) * M)]

            temp_scales = self.lower_bound_scale(
                scales[:, (M * k):((k + 1) * M)])  # scales是方差，所以下方在标准正态基础上，直接/scales，起到方差作用

            values = torch.abs(values)

            upper = self._standardized_cumulative((half - values) / temp_scales)
            lower = self._standardized_cumulative((-half - values) / temp_scales)

            if likelihood == None:
                likelihood = (upper - lower) * weights[:, (M * k):((k + 1) * M)]  # 指定对应的M个通道
            else:
                likelihood += (upper - lower) * weights[:, (M * k):((k + 1) * M)]  # 指定对应的M个通道

        return likelihood

    def forward(self, inputs, scales, means=None, weights=None):
        outputs = self.quantize(inputs,
                                 'noise' if self.training else 'dequantize',
                                 means=None)  # changed: means=None
        # GMM
        likelihood = self._likelihood(outputs, scales, means, weights)
        if self.use_likelihood_bound:
            likelihood = self.likelihood_lower_bound(likelihood)
        return outputs, likelihood
