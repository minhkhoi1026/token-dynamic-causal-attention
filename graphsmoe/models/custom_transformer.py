import torch
import torch.nn as nn
from graphsmoe.models.custom_layers import FMoE, FMoELinear
import math

class _Expert(nn.Module):
    """
    An expert using 2 FMoELinear modules to speed up the computation of experts
    within one worker.
    """

    def __init__(self, num_expert, d_model, d_hidden, activation, rank=0):
        super().__init__()
        self.htoh4 = FMoELinear(num_expert, d_model, d_hidden, bias=True, rank=rank)
        self.h4toh = FMoELinear(num_expert, d_hidden, d_model, bias=True, rank=rank)
        self.activation = activation

    def forward(self, inp, fwd_expert_count):
        """
        First expand input to 4h (the hidden size is variable, but is called h4
        for convenience). Then perform activation. Finally shirink back to h.
        """
        x = self.htoh4(inp, fwd_expert_count)
        x = self.activation(x)
        x = self.h4toh(x, fwd_expert_count)
        return x

class _SharedExpert(nn.Module):
    """
    An expert using 2 nn.Linear modules.
    """

    def __init__(self, num_expert, d_model, d_hidden, activation):
        super().__init__()
        # Use square brackets to create a list for ModuleList
        self.htoh4 = nn.ModuleList([nn.Linear(d_model, d_hidden, bias=True) for _ in range(num_expert)])
        self.h4toh = nn.ModuleList([nn.Linear(d_hidden, d_model, bias=True) for _ in range(num_expert)])
        self.activation = activation
        self.num_expert = num_expert

    def forward(self, inp):
        """
        Process the input through multiple experts and aggregate the results.
        
        Args:
            inp: Input tensor of shape [batch_size, d_model]
            
        Returns:
            Tensor of shape [batch_size, d_model]
        """
        expert_outputs = None
        for i in range(self.num_expert):
            if expert_outputs is None:
                expert_outputs = self.h4toh[i](self.activation(self.htoh4[i](inp)))
            else:
                expert_outputs += self.h4toh[i](self.activation(self.htoh4[i](inp)))
        
        return expert_outputs

class FMoETransformerMLP(FMoE):
    """
    A complete MoE MLP module in a Transformer block.
    * `activation` is the activation function to be used in MLP in each expert.
    * `d_hidden` is the dimension of the MLP layer.
    """

    def __init__(
        self,
        num_expert=32,
        num_shared_expert=0,
        num_null_expert=0,
        d_model=1024,
        d_hidden=4096,
        activation=torch.nn.GELU(),
        expert_dp_comm="none",
        expert_rank=0,
        moe_top_k=2,
        threshold=0.5,
        **kwargs
    ):
        super().__init__(
            num_expert=num_expert-num_shared_expert+num_null_expert, num_null_expert=num_null_expert, d_model=d_model, moe_top_k=moe_top_k, threshold=threshold, **kwargs
        )
        self.experts = _Expert(
            num_expert-num_shared_expert + num_null_expert, d_model, d_hidden, activation, rank=expert_rank
        )
        self.num_shared_expert = num_shared_expert
        self.num_null_expert = num_null_expert
        if self.num_shared_expert > 0:
            self.shared_experts = _SharedExpert(
                num_shared_expert, d_model, d_hidden, activation
            )
        else:
            self.shared_experts = None
        
        self.mark_parallel_comm(expert_dp_comm)

    def forward(self, inp: torch.Tensor, **kwargs):
        """
        This module wraps up the FMoE module with reshape, residual and layer
        normalization.
        """
        original_shape = inp.shape
        inp = inp.reshape(-1, self.d_model)
        output = super().forward(inp, **kwargs)
        if self.shared_experts:
            output += self.shared_experts(inp)
        return output.reshape(original_shape)
