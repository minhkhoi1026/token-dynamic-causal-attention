import torch
import torch.nn as nn
import torch.nn.functional as F

from fmoe.gates.base_gate import BaseGate

__all__ = [
    "CustomNaiveGate_Balance_SMoE",
    "CustomNaiveGate_Balance_XMoE",
    "CustomNaiveGate_Balance_AdaSMoE",
    "CustomNaiveGate_Balance_SimilarityInformSMoE"
]


class CustomNaiveGate_Balance_SMoE(BaseGate):
    def __init__(self, d_model, num_expert, world_size, top_k=2, g_blance=False, 
                 threshold=0.5, sym=False, norm_type="", alpha=0.9, beta=0.9, gamma=0.9, 
                 layerth=0, softmax_temp=1.0, **kwargs):
        super().__init__(num_expert, world_size)
        self.gate = nn.Linear(d_model, self.tot_expert)
        self.top_k = top_k
        self.dense_moe_flag = False
        self.g_blance = g_blance
        self.loss = None

    def set_load_balance(self, gate, gate_top_k_idx,):

        score = F.softmax(gate, dim=-1)
        valid_idx = gate_top_k_idx[gate_top_k_idx > -1]
        fraction_expert = (
            torch.scatter_add(
                torch.zeros(self.tot_expert, device=valid_idx.device),
                0,
                valid_idx,
                torch.ones_like(valid_idx, dtype=torch.float),
            )
            / valid_idx.numel()
        )
        prob_expert = score.sum(dim=0) / valid_idx.numel()

        loss = (fraction_expert * prob_expert).sum() * self.tot_expert
        self.loss = loss

    def forward(self, inp, prev_gate_top_k_idx=None, prev_adj=None, return_all_scores=False, is_warmup=False, **kwargs):

        gate = self.gate(inp)

        if self.dense_moe_flag:
            gate = torch.ones_like(gate)  # average the importance of all experts
            gate_top_k_val, gate_top_k_idx = torch.topk(
                gate, k=self.tot_expert, dim=-1, largest=True, sorted=False
            )
            gate_top_k_val = gate_top_k_val.view(-1, self.tot_expert)
        else:
            gate_top_k_val, gate_top_k_idx = torch.topk(
                gate, k=self.top_k, dim=-1, largest=True, sorted=False
            )  # [.. x top_k]
            gate_top_k_val = gate_top_k_val.view(-1, self.top_k)  # (BxL) x 1 x top_k

        gate_score = F.softmax(gate_top_k_val, dim=-1)
        if self.g_blance:
            self.set_load_balance(gate, gate_top_k_idx)

        if return_all_scores:
            return gate_top_k_idx, gate_score, gate
        return gate_top_k_idx, gate_score

class CustomNaiveGate_Balance_XMoE(BaseGate):
    def __init__(self, d_model, num_expert, world_size, top_k=2, g_blance=False, **kwargs):
        super().__init__(num_expert, world_size)
        self.gate = nn.Linear(d_model, self.tot_expert)
        self.top_k = top_k
        self.dense_moe_flag = False
        self.g_balance = g_blance
        self.loss = 0.0

        expert_embeddings = torch.empty(num_expert, 8)
        torch.nn.init.orthogonal_(expert_embeddings, gain=0.32)
        self.register_parameter(
            "expert_embeddings", torch.nn.Parameter(expert_embeddings)
        )

        self.inp_reduction = torch.nn.Linear(d_model, 8, bias=False)

    def set_load_balance(self, gate, gate_top_k_idx):
        # gate_top_k_idx (tokens_number, top-k)
        # gate_top_k_val (tokens_number, top-k)

        score = F.softmax(gate / 0.3, dim=-1)
        valid_idx = gate_top_k_idx[gate_top_k_idx > -1]
        fraction_expert = (
            torch.scatter_add(
                torch.zeros(self.tot_expert, device=valid_idx.device),
                0,
                valid_idx,
                torch.ones_like(valid_idx, dtype=torch.float),
            )
            / valid_idx.numel()
        )
        prob_expert = score.sum(dim=0) / valid_idx.numel()

        loss = (fraction_expert * prob_expert).sum() * self.tot_expert
        self.loss = loss

    def forward(self, inp, return_all_scores=False, **kwargs):

        reduced_inp = self.inp_reduction(inp)
        with torch.no_grad():
            expert_embeddings_norm = self.expert_embeddings.norm(
                p=2.0, dim=1, keepdim=True
            )
            self.expert_embeddings.mul_(1.5 / expert_embeddings_norm)

        gate = self._cosine(reduced_inp, self.expert_embeddings)
        gate = self._make_finite(gate)

        if self.dense_moe_flag:
            gate = torch.ones_like(gate)  # average the importance of all experts
            gate_top_k_val, gate_top_k_idx = torch.topk(
                gate, k=self.tot_expert, dim=-1, largest=True, sorted=False
            )
            gate_top_k_val = gate_top_k_val.view(-1, self.tot_expert)
        else:
            gate_top_k_val, gate_top_k_idx = torch.topk(
                gate, k=self.top_k, dim=-1, largest=True, sorted=False
            )  # [.. x top_k]
            gate_top_k_val = gate_top_k_val.view(-1, self.top_k)  # (BxL) x 1 x top_k

        gate_score = F.softmax(gate_top_k_val, dim=-1)
        if self.g_balance:
            self.set_load_balance(gate, gate_top_k_idx)

        if return_all_scores:
            return gate_top_k_idx, gate_score, gate
        return gate_top_k_idx, gate_score

    def _cosine(self, mat1, mat2, eps=1e-4):
        assert mat1.dim() == 2
        assert mat2.dim() == 2
        # mat1 = F.normalize(mat1, p=2.0, dim=1, eps=eps)
        mat2 = F.normalize(mat2.float(), p=2.0, dim=1, eps=eps)
        return mat1.float().matmul(mat2.transpose(0, 1)).type_as(mat1)

    def _make_finite(self, scores):
        ok = scores.isfinite()
        if not ok.all():
            # NaNs here can break the assignment algorithm
            scores[~ok] = scores[ok].min()
        return scores

class CustomNaiveGate_Balance_SharedIsolation_SMoE(BaseGate):
    def __init__(self, d_model, num_expert, world_size, num_shared_experts=1, top_k=2, g_blance=False, **kwargs):
        super().__init__(num_expert, world_size)
        self.gate = nn.Linear(d_model, self.tot_expert)
        self.top_k = top_k
        self.dense_moe_flag = False
        self.g_blance = g_blance
        self.loss = None

    def set_load_balance(self, gate, gate_top_k_idx,):

        score = F.softmax(gate, dim=-1)
        valid_idx = gate_top_k_idx[gate_top_k_idx > -1]
        fraction_expert = (
            torch.scatter_add(
                torch.zeros(self.tot_expert, device=valid_idx.device),
                0,
                valid_idx,
                torch.ones_like(valid_idx, dtype=torch.float),
            )
            / valid_idx.numel()
        )
        prob_expert = score.sum(dim=0) / valid_idx.numel()

        loss = (fraction_expert * prob_expert).sum() * self.tot_expert
        self.loss = loss

    def forward(self, inp, prev_gate_top_k_idx=None, prev_adj=None, return_all_scores=False, is_warmup=False, **kwargs):

        gate = self.gate(inp)

        if self.dense_moe_flag:
            gate = torch.ones_like(gate)  # average the importance of all experts
            gate_top_k_val, gate_top_k_idx = torch.topk(
                gate, k=self.tot_expert, dim=-1, largest=True, sorted=False
            )
            gate_top_k_val = gate_top_k_val.view(-1, self.tot_expert)
        else:
            gate_top_k_val, gate_top_k_idx = torch.topk(
                gate, k=self.top_k, dim=-1, largest=True, sorted=False
            )  # [.. x top_k]
            gate_top_k_val = gate_top_k_val.view(-1, self.top_k)  # (BxL) x 1 x top_k

        gate_score = F.softmax(gate_top_k_val, dim=-1)
        if self.g_blance:
            self.set_load_balance(gate, gate_top_k_idx)

        if return_all_scores:
            return gate_top_k_idx, gate_score, gate
        return gate_top_k_idx, gate_score

class CustomNaiveGate_Balance_AdaSMoE(BaseGate):
    def __init__(self, d_model, num_expert, world_size, top_k=2, g_blance=False, num_null_expert=0,
                **kwargs):
        super().__init__(num_expert, world_size)
        self.num_null_expert = num_null_expert
        self.num_expert = num_expert - num_null_expert
        self.tot_expert = num_expert
        self.gate = nn.Linear(d_model, self.tot_expert)
        self.top_k = top_k
        self.dense_moe_flag = False
        self.g_blance = g_blance
        self.loss = None

    def set_load_balance(self, gate, gate_top_k_idx):
        # Calculate softmax scores for all experts
        score = F.softmax(gate, dim=-1)
        
        # Get valid indices (non-padding tokens)
        valid_idx = gate_top_k_idx[gate_top_k_idx > -1]
        
        fraction_expert = (
            torch.scatter_add(
                torch.zeros(self.tot_expert, device=valid_idx.device),
                0,
                valid_idx,
                torch.ones_like(valid_idx, dtype=torch.float),
            ) / valid_idx.numel()
        )

        prob_expert = score.sum(dim=0) / valid_idx.numel()
        
        if self.num_null_expert > 0:
            null_expert_avg_fraction = fraction_expert[self.num_expert:].sum() / self.num_null_expert
            
            modified_fraction = torch.zeros_like(fraction_expert)
            modified_fraction[:self.num_expert] = fraction_expert[:self.num_expert]  # True experts
            modified_fraction[self.num_expert:] = null_expert_avg_fraction  # All null experts share same value

            loss = (modified_fraction * prob_expert).sum() * self.tot_expert
        else:
            loss = (fraction_expert * prob_expert).sum() * self.tot_expert
            
        self.loss = loss

    def forward(self, inp, return_all_scores=False, **kwargs):
        gate = self.gate(inp)
        
        gate_top_k_val, gate_top_k_idx = torch.topk(
            gate, k=self.top_k, dim=-1, largest=True, sorted=False
        )  # [.. x top_k]
        
        gate_top_k_val = gate_top_k_val.view(-1, self.top_k)  # (BxL) x 1 x top_k
        
        # Create a mask to identify true experts (non-null experts) within top-k selection
        is_true_expert = (gate_top_k_idx < self.num_expert).view(-1, self.top_k)
        
        masked_gate_val = gate_top_k_val.clone()
        masked_gate_val[~is_true_expert] = float('-inf')
        
        # Normalize only over the true experts within the top-k selection
        gate_score = F.softmax(masked_gate_val, dim=-1)
        gate_score = gate_score * is_true_expert.float()        
        
        if self.g_blance:
            self.set_load_balance(gate, gate_top_k_idx)
        
        if return_all_scores:
            return gate_top_k_idx, gate_score, gate
        
        return gate_top_k_idx, gate_score


class CustomNaiveGate_Balance_SimilarityInformSMoE(BaseGate):
    def __init__(self, d_model, num_expert, world_size, top_k=2, g_blance=False, alpha=0.2, **kwargs):
        super().__init__(num_expert, world_size)
        self.gate = nn.Linear(d_model, self.tot_expert)
        self.top_k = top_k
        self.dense_moe_flag = False
        self.g_blance = g_blance
        self.loss = None
        self.alpha = alpha

    def set_load_balance(self, gate, gate_top_k_idx,):

        score = F.softmax(gate, dim=-1)
        valid_idx = gate_top_k_idx[gate_top_k_idx > -1]
        fraction_expert = (
            torch.scatter_add(
                torch.zeros(self.tot_expert, device=valid_idx.device),
                0,
                valid_idx,
                torch.ones_like(valid_idx, dtype=torch.float),
            )
            / valid_idx.numel()
        )
        prob_expert = score.sum(dim=0) / valid_idx.numel()

        loss = (fraction_expert * prob_expert).sum() * self.tot_expert
        self.loss = loss

    def forward(self, inp, attn_out, return_all_scores=False, **kwargs):
        L = attn_out.shape[-2] # context length
        
        mask = -1e6*(torch.triu(torch.ones(L, L)).to(inp.device))
        mask[0,0] = 0.
        attn_out = attn_out.detach()
        simu = (attn_out@(attn_out.transpose(-2, -1)) + mask).softmax(dim = -1)
        simu = (1 - self.alpha)*(simu) + self.alpha*(torch.eye(L).to(inp.device))
        
        raw_gate = self.gate(inp)
        gate = F.softmax(raw_gate, dim=-1)
        
        gate = simu @ (gate.view(-1, L, self.tot_expert))
        gate = gate.view(-1, self.tot_expert)

        if self.dense_moe_flag:
            gate = torch.ones_like(gate)  # average the importance of all experts
            gate_top_k_val, gate_top_k_idx = torch.topk(
                gate, k=self.tot_expert, dim=-1, largest=True, sorted=False
            )
            gate_top_k_val = gate_top_k_val.view(-1, self.tot_expert)
        else:
            gate_top_k_val, gate_top_k_idx = torch.topk(
                gate, k=self.top_k, dim=-1, largest=True, sorted=False
            )  # [.. x top_k]
            gate_top_k_val = gate_top_k_val.view(-1, self.top_k)  # (BxL) x 1 x top_k

        gate_score = gate_top_k_val/(gate_top_k_val.sum(-1, keepdim = True) + 1e-6)
        if self.g_blance:
            self.set_load_balance(raw_gate, gate_top_k_idx)

        if return_all_scores:
            return gate_top_k_idx, gate_score, raw_gate
        return gate_top_k_idx, gate_score
