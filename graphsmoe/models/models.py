import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from graphsmoe.models.custom_transformer import FMoETransformerMLP
from graphsmoe.custom_gates import *
from graphsmoe.models.layer_attn import CrossLayerTransformer

# Size notations:
# B = batch_size, H = hidden_size, M = block_size, L = attn_span
def _skew(X, pad_value):
    """shift every row 1 step to right"""
    # X = B x M x L
    B, M, L = X.size()
    X = F.pad(X, (0, M + 1), value=pad_value)  # B x M x (L+M+1)
    X = X.view(B, -1)  # B x ML+MM+M
    X = X[:, :-M]  # B x ML+MM
    X = X.view(B, M, M + L)  # B x M x L+M
    return X


def _unskew(X):
    """reverse _skew operation"""
    # X = B x M x L+M
    B, M, L = X.size()
    L -= M
    X = X.view(B, -1)  # B x ML+MM
    X = F.pad(X, (0, M))  # B x ML+MM+M
    X = X.view(B, M, M + L + 1)  # B x M x L+M+1
    X = X[:, :, :L]  # B x M x L
    return X


class SeqAttention(nn.Module):
    """Sequential self-attention layer.
    Each token will attend to its previous fixed number of steps.
    Note that attention doesn't include the current step itself.
    """

    def __init__(self, hidden_size, attn_span, dropout, adapt_span_params, **kwargs):
        nn.Module.__init__(self)
        self.dropout = nn.Dropout(dropout)
        self.hidden_size = hidden_size  # size of a single head
        self.attn_span = attn_span
        self.adapt_span_enabled = adapt_span_params["adapt_span_enabled"]
        if self.adapt_span_enabled:
            self.adaptive_span = AdaptiveSpan(
                attn_span=attn_span, **adapt_span_params, **kwargs
            )

    def forward(self, query, key, value, key_pe):
        # query size = B x M x H
        # key, value sizes = B x (M+L) x H

        if self.adapt_span_enabled:
            # [optional] trim out memory to reduce unnecessary computation
            key, value, key_pe = self.adaptive_span.trim_memory(
                query, key, value, key_pe
            )

        # compute attention from context
        # B x M (dest) x (M+L) (src)
        attn_cont = torch.matmul(query, key.transpose(-1, -2))
        attn_cont = _unskew(attn_cont)  # B x M x L

        # compute the effect of position embedding
        attn_pos = torch.matmul(query, key_pe)  # B x M x L_pos
        attn = attn_cont + attn_pos

        attn = attn / math.sqrt(self.hidden_size)  # B x M X L_pos
        attn = F.softmax(attn, dim=-1)

        if self.adapt_span_enabled:
            # trim attention lengths according to the learned span
            attn = self.adaptive_span(attn)
        attn = self.dropout(attn)  # B x M X L_pos

        attn_cont = _skew(attn, 0)  # B x M X (L+M)
        out = torch.matmul(attn_cont, value)  # B x M x H
        return out

    def get_cache_size(self):
        if self.adapt_span_enabled:
            return self.adaptive_span.get_cache_size()
        else:
            return self.attn_span

class LinearWithNoise(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, noise_std=0.1, mode='add'):
        super().__init__(in_features, out_features, bias)
        
        self.noise_std = noise_std
        
        self.mode = mode

    def forward(self, input):
        if self.noise_std > 0:
            if self.mode == 'mul':
                mean = torch.ones_like(self.weight)
                stddev = (self.noise_std / (1.0 - self.noise_std))**0.5
                epsilon = torch.normal(mean = mean, std = stddev)
                return F.linear(input, self.weight * epsilon, self.bias)
            elif self.mode == 'add':
                noise = torch.randn_like(self.weight) * self.noise_std
                return F.linear(input, self.weight + noise, self.bias)
            else:
                raise ValueError(f"Unknown noise mode: {self.mode}")
        else:
            return super().forward(input)

class MultiHeadSeqAttention(nn.Module):
    def __init__(self, hidden_size, nb_heads, **kwargs):
        nn.Module.__init__(self)
        assert hidden_size % nb_heads == 0
        self.nb_heads = nb_heads
        self.head_dim = hidden_size // nb_heads
        self.attn = SeqAttention(hidden_size=self.head_dim, nb_heads=nb_heads, **kwargs)
        self.proj_query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.proj_out = nn.Linear(hidden_size, hidden_size, bias=False)
        self.proj_key = nn.Linear(hidden_size, hidden_size, bias=False)
        
        wv_noise_std = kwargs.get('wv_noise_std', 0.0)
        wv_noise_mode = kwargs.get('wv_noise_mode', 'add')
        self.proj_val = LinearWithNoise(hidden_size, hidden_size, bias=False, 
                                        noise_std=wv_noise_std, mode=wv_noise_mode)

    def head_reshape(self, x):
        K = self.nb_heads
        D = self.head_dim
        x = x.view(x.size()[:-1] + (K, D))  # B x (M+L) x K x D
        x = x.transpose(1, 2).contiguous()  # B x K x (M+L) x D
        x = x.view(-1, x.size(-2), x.size(-1))  # B_K x (M+L) x D
        return x

    def forward(self, query, key, value, key_pe):
        B = query.size(0)
        K = self.nb_heads
        D = self.head_dim
        M = query.size(1)

        query = self.proj_query(query)
        query = self.head_reshape(query)
        value = self.proj_val(value)
        value = self.head_reshape(value)
        key = self.proj_key(key)
        key = self.head_reshape(key)

        out = self.attn(query, key, value, key_pe)  # B_K x M x D
        out = out.view(B, K, M, D)  # B x K x M x D
        out = out.transpose(1, 2).contiguous()  # B x M x K x D
        out = out.view(B, M, -1)  # B x M x K_D
        out = self.proj_out(out)
        return out

class MultiHeadSeqSymAttention(nn.Module):
    def __init__(self, hidden_size, nb_heads, **kwargs):
        nn.Module.__init__(self)
        assert hidden_size % nb_heads == 0
        self.nb_heads = nb_heads
        self.head_dim = hidden_size // nb_heads
        self.attn = SeqAttention(hidden_size=self.head_dim, nb_heads=nb_heads, **kwargs)
        # self.proj_query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.proj_out = nn.Linear(hidden_size, hidden_size, bias=False)
        self.proj_val = nn.Linear(hidden_size, hidden_size, bias=False)
        self.proj_key = nn.Linear(hidden_size, hidden_size, bias=False)

    def head_reshape(self, x):
        K = self.nb_heads
        D = self.head_dim
        x = x.view(x.size()[:-1] + (K, D))  # B x (M+L) x K x D
        x = x.transpose(1, 2).contiguous()  # B x K x (M+L) x D
        x = x.view(-1, x.size(-2), x.size(-1))  # B_K x (M+L) x D
        return x

    def forward(self, query, key, value, key_pe):
        B = query.size(0)
        K = self.nb_heads
        D = self.head_dim
        M = query.size(1)

        query = self.proj_key(query)
        query = self.head_reshape(query)
        value = self.proj_val(value)
        value = self.head_reshape(value)
        key = self.proj_key(key)
        key = self.head_reshape(key)

        out = self.attn(query, key, value, key_pe)  # B_K x M x D
        out = out.view(B, K, M, D)  # B x K x M x D
        out = out.transpose(1, 2).contiguous()  # B x M x K x D
        out = out.view(B, M, -1)  # B x M x K_D
        out = self.proj_out(out)
        return out


class FeedForwardLayer(nn.Module):
    def __init__(self, hidden_size, inner_hidden_size, dropout, **kwargs):
        nn.Module.__init__(self)
        self.fc1 = nn.Linear(hidden_size, inner_hidden_size)
        self.fc2 = nn.Linear(inner_hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h):
        h1 = F.relu(self.fc1(h))
        h1 = self.dropout(h1)
        h2 = self.fc2(h1)
        return h2


class CustomizedMoEPositionwiseFF(FMoETransformerMLP):
    def __init__(
        self,
        gate,
        hidden_size,
        inner_hidden_size,
        dropout,
        pre_lnorm=False,
        moe_num_expert=16,
        moe_top_k=2,
        moe_num_shared_expert=0,
        moe_num_null_expert=0,
        g_blance=False,
        gate_sym=False,
        gate_adj_init_type="zeros",
        gate_norm_type="l1",
        gate_name=None,
        gate_threshold=0.5,
        gate_alpha=0.9,
        gate_alpha_token=0.8,
        gate_beta=0.9,
        gate_gamma=0.9,
        gate_softmax_temp=1.0,
        layerth=0,
    ):
        activation = nn.Sequential(nn.ReLU(), nn.Dropout(dropout))
        super().__init__(
            num_expert=moe_num_expert,
            num_shared_expert=moe_num_shared_expert,
            num_null_expert=moe_num_null_expert,
            d_model=hidden_size,
            d_hidden=inner_hidden_size,
            moe_top_k=moe_top_k,
            activation=activation,
            gate=gate,
            g_blance=g_blance,
            gate_sym=gate_sym,
            gate_adj_init_type=gate_adj_init_type,
            gate_norm_type=gate_norm_type,
            gate_name=gate_name,
            gate_threshold=gate_threshold,
            gate_alpha=gate_alpha,
            gate_alpha_token=gate_alpha_token,
            gate_beta=gate_beta,
            gate_gamma=gate_gamma,
            layerth=layerth,
            gate_softmax_temp=gate_softmax_temp
        )
        self.pre_lnorm = pre_lnorm
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.gate_name = gate_name
        self.num_shared_expert = moe_num_shared_expert
        self.moe_num_null_expert = moe_num_null_expert

    def forward(self, inp, **kwargs):
        if self.pre_lnorm:
            ##### layer normalization + positionwise feed-forward
            core_out = self.dropout(super().forward(self.layer_norm(inp, **kwargs)))

            ##### residual connection
            output = core_out + inp
        
        else:
            ##### positionwise feed-forward
            core_out = self.dropout(super().forward(inp, **kwargs))

            ##### residual connection + layer normalization
            output = self.layer_norm(inp + core_out)
            
        return output

class TransformerSeqLayer(nn.Module):
    def __init__(
        self,
        hidden_size,
        inner_hidden_size,
        dropout,
        s,
        g,
        f,
        gate_name,
        moe_top_k,
        moe_num_expert,
        moe_num_shared_expert,
        moe_num_null_expert,
        g_blance,
        layerth,
        gate_sym,
        gate_adj_init_type,
        gate_norm_type,
        gate_threshold,
        gate_alpha,
        gate_alpha_token,
        gate_beta,
        gate_gamma,
        gate_softmax_temp,
        wv_noise_std,
        wv_noise_mode,
        **kwargs,
    ):
        nn.Module.__init__(self)
        if gate_name in ["smoe", "smoe-dropout"]:
            gate = CustomNaiveGate_Balance_SMoE
        elif gate_name == "xmoe":
            gate = CustomNaiveGate_Balance_XMoE
        elif gate_name == "graph_global":
            gate = CustomGlobalAdjGraphGate_Balance_SMoE
        elif gate_name == "graph_global_per_epoch":
            gate = CustomGlobalAdjGraphGate_Balance_SMoE_PerEpochUpdate
        elif gate_name == "xmoe_graph_global_per_epoch":
            gate = CustomGlobalAdjGraphGate_Balance_XMoE_PerEpochUpdate
        elif gate_name == "graph_global_sparse_per_epoch":
            gate = CustomGlobalAdjSparseGraphGate_Balance_SMoE_PerEpochUpdate
        elif gate_name == "graph_global_similarity_inform_per_epoch":
            gate = CustomGlobalAdjGraphGate_Balance_SimilarityInformSMoE_PerEpochUpdate
        elif gate_name == "adamoe":
            gate = CustomNaiveGate_Balance_AdaSMoE
        elif gate_name == "similarity_inform_smoe":
            gate = CustomNaiveGate_Balance_SimilarityInformSMoE
        else:
            raise NotImplementedError(f"{gate_name} has not been implemented yet!")
        
        self.attn = (
            MultiHeadSeqAttention(hidden_size=hidden_size, dropout=dropout, **kwargs)
            if s == "s"
            else None
        )
        self.smoe = (
            CustomizedMoEPositionwiseFF(
                gate,
                hidden_size=hidden_size,
                inner_hidden_size=inner_hidden_size,
                dropout=dropout,
                moe_top_k=moe_top_k,
                moe_num_expert=moe_num_expert,
                moe_num_shared_expert=moe_num_shared_expert,
                moe_num_null_expert=moe_num_null_expert,
                g_blance=g_blance,
                gate_sym=gate_sym,
                gate_adj_init_type=gate_adj_init_type,
                gate_name=gate_name,
                gate_threshold=gate_threshold,
                gate_alpha=gate_alpha,
                gate_alpha_token=gate_alpha_token,
                gate_beta=gate_beta,
                gate_gamma=gate_gamma,
                gate_norm_type=gate_norm_type,
                gate_softmax_temp=gate_softmax_temp,
                layerth=layerth,
            )
            if g == "g"
            else None
        )

        self.ff = (
            FeedForwardLayer(
                hidden_size=hidden_size,
                inner_hidden_size=inner_hidden_size,
                dropout=dropout,
            )
            if f == "f"
            else None
        )
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.norm3 = nn.LayerNorm(hidden_size)

        self.use_attn = s == "s"
        self.use_smoe = g == "g" or g == "M"
        self.use_ff = f == "f"
        self.g = g

    def forward(self, h, h_cache, key_pe, is_gate_adj_warmup=False):
        # h = B x M x H
        # h_cache = B x L x H
        attn_out = None
        if self.use_attn:
            h_all = torch.cat([h_cache, h], dim=1)  # B x (M+L) x H
            attn_out = self.attn(h, h_all, h_all, key_pe)
            h = self.norm1(h + attn_out)  # B x M x H
        if self.use_smoe:
            smoe_out = self.smoe(h, is_gate_adj_warmup=is_gate_adj_warmup, attn_out=attn_out)
            h = self.norm2(h + smoe_out)  # B x M x H
        if self.use_ff:
            ff_out = self.ff(h)
            h = self.norm3(h + ff_out)  # B x M x H
        return h


class TransformerSeq(nn.Module):
    def __init__(
        self,
        vocab_size,
        hidden_size,
        inner_hidden_size,
        nb_heads,
        nb_layers,
        attn_span,
        architecture,
        base_arch,
        gate_name,
        dropout,
        moe_top_k,
        moe_num_expert,
        moe_num_shared_expert,
        moe_num_null_expert,
        g_blance,
        gamma1,
        gamma2,
        mu,
        beta1,
        beta2,
        gate_sym,
        gate_adj_init_type,
        gate_threshold,
        gate_norm_type,
        gate_alpha,
        gate_alpha_token,
        gate_beta,
        gate_gamma,
        gate_softmax_temp,
        use_layer_attn,
        wv_noise_std,
        wv_noise_mode,
        **kwargs,
    ):
        nn.Module.__init__(self)
        # token embeddings
        self.in_emb = nn.Embedding(vocab_size, hidden_size)
        self.out_emb = nn.Linear(hidden_size, vocab_size)
        # position embeddings
        self.key_pe = nn.Parameter(torch.randn(1, hidden_size // nb_heads, attn_span))
        self.arch = architecture
        
        # Attention across layers
        self.use_layer_attn = use_layer_attn
        if self.use_layer_attn:
            self.layer_attn = CrossLayerTransformer(hidden_size, nb_heads, inner_hidden_size, dropout)

        arch = architecture
        self.attn_layer_count = arch.count("s")
        self.layers = nn.ModuleList()
        if base_arch == "transformer":
            self.layers.extend(
                TransformerSeqLayer(
                    hidden_size=hidden_size,
                    inner_hidden_size=inner_hidden_size,
                    s=arch[2 * i],
                    g=arch[2 * i + 1],
                    f=None,
                    gate_name=gate_name,
                    nb_heads=nb_heads,
                    dropout=dropout,
                    moe_top_k=moe_top_k,
                    moe_num_expert=moe_num_expert,
                    moe_num_shared_expert=moe_num_shared_expert,
                    moe_num_null_expert=moe_num_null_expert,
                    g_blance=g_blance,
                    attn_span=attn_span,
                    gamma1=gamma1,
                    gamma2=gamma2,
                    mu=mu,
                    beta1=beta1,
                    beta2=beta2,
                    layerth=i,
                    gate_sym=gate_sym,
                    gate_adj_init_type=gate_adj_init_type,
                    gate_norm_type=gate_norm_type,
                    gate_threshold=gate_threshold,
                    gate_alpha=gate_alpha,
                    gate_alpha_token=gate_alpha_token,
                    gate_beta=gate_beta,
                    gate_gamma=gate_gamma,
                    gate_softmax_temp=gate_softmax_temp,
                    wv_noise_std=wv_noise_std,
                    wv_noise_mode=wv_noise_mode,
                    **kwargs,
                )
                for i in range(nb_layers)
            )
        elif base_arch == "glam":
            for i in range(nb_layers):
                self.layers.extend(
                    [
                        TransformerSeqLayer(
                            hidden_size=hidden_size,
                            inner_hidden_size=inner_hidden_size,
                            s=arch[4 * i],
                            g=arch[4 * i + 1],
                            f=None,
                            gate_name=gate_name,
                            nb_heads=nb_heads,
                            dropout=dropout,
                            moe_top_k=moe_top_k,
                            moe_num_expert=moe_num_expert,
                            moe_num_shared_expert=moe_num_shared_expert,
                            moe_num_null_expert=moe_num_null_expert,
                            g_blance=g_blance,
                            attn_span=attn_span,
                            layerth=i,
                            gate_sym=gate_sym,
                            gate_adj_init_type=gate_adj_init_type,
                            gate_norm_type=gate_norm_type,
                            gate_threshold=gate_threshold,
                            gate_alpha=gate_alpha,
                            gate_alpha_token=gate_alpha_token,
                            gate_beta=gate_beta,
                            gate_gamma=gate_gamma,
                            gate_softmax_temp=gate_softmax_temp,
                            wv_noise_std=wv_noise_std,
                            wv_noise_mode=wv_noise_mode,
                            **kwargs,
                        ),
                        TransformerSeqLayer(
                            hidden_size=hidden_size,
                            inner_hidden_size=inner_hidden_size,
                            s=arch[4 * i + 2],
                            g=None,
                            f=arch[4 * i + 3],
                            gate_name=gate_name,
                            nb_heads=nb_heads,
                            dropout=dropout,
                            moe_top_k=moe_top_k,
                            moe_num_expert=moe_num_expert,
                            moe_num_shared_expert=moe_num_shared_expert,
                            moe_num_null_expert=moe_num_null_expert,
                            g_blance=g_blance,
                            attn_span=attn_span,
                            layerth=i,
                            gate_sym=gate_sym,
                            gate_adj_init_type=gate_adj_init_type,
                            gate_norm_type=gate_norm_type,
                            gate_threshold=gate_threshold,
                            gate_alpha=gate_alpha,
                            gate_alpha_token=gate_alpha_token,
                            gate_beta=gate_beta,
                            gate_gamma=gate_gamma,
                            gate_softmax_temp=gate_softmax_temp,
                            wv_noise_std=wv_noise_std,
                            wv_noise_mode=wv_noise_mode,
                            **kwargs,),
                    ]
                )

        else:
            raise RuntimeError(
                "wrong type of base architecture - must be 'transformer' or 'glam'"
            )

    def forward(self, x, h_cache, is_gate_adj_warmup, num_neighbour=6, passing_degree=9):
        # x size = B x M
        block_size = x.size(1)
        h = self.in_emb(x)  # B x M x H
        h_cache_next = []
        
        if self.use_layer_attn:
            h_across_layers = h.unsqueeze(1)  # (4, 1, 256, 128)
        
        for l, layer in enumerate(self.layers):
            # attention cross layer
            if self.use_layer_attn and l > 0:
                h_across_layers, h = self.layer_attn(h_across_layers, h)
                
            if layer.use_attn:
                cache_size = layer.attn.attn.get_cache_size()
                if cache_size > block_size:
                    h_cache_next_l = torch.cat(
                        [h_cache[l][:, -cache_size + block_size :, :], h], dim=1
                    ).detach()
                else:
                    h_cache_next_l = h[:, -cache_size:, :].detach()
                h_cache_next.append(h_cache_next_l)
                h = layer(h, h_cache[l], self.key_pe,
                                          is_gate_adj_warmup=is_gate_adj_warmup)  # B x M x H
            else:
                h = layer(h, [], self.key_pe)

        # conduct message passing on layer, only during inference time
        if self.use_layer_attn and not self.training:
            # do the message passing on layer attention
            self_attn_module = self.layer_attn.encoder.layers[0].self_attn
            B, N, H = h.shape
            h_across_layers = h_across_layers.transpose(1, 2)
            # [B, N, L+1, H] -> [B*N, L+1, H]
            h_across_layers = h_across_layers.reshape(B * N, h_across_layers.size(2), H)
            _, attn_matrix = self_attn_module(h_across_layers, h_across_layers, h_across_layers, 
                                              need_weights=True, 
                                              average_attn_weights=True)
            # set main diagonal of attn matrix to 0
            attn_matrix = attn_matrix.masked_fill(torch.eye(attn_matrix.size(1), device=attn_matrix.device).bool(), 0)
            # keep only num_neighbor largest value of each row of each token
            indices = torch.topk(attn_matrix, k=num_neighbour, dim=-1).indices
            mask = torch.zeros_like(attn_matrix)
            mask.scatter_(-1, indices, 1)

            attn_matrix = attn_matrix.masked_fill(mask == 0, float('-inf'))

            # Apply softmax to each row
            attn_matrix = F.softmax(attn_matrix, dim=-1)

            # consider attn_matrix be the adjacency matrix, and h_across_layers be starting embedding,
            # message passing `passing_degree` times
            attn_matrix_clone = attn_matrix.clone()
            while passing_degree > 0:
                if passing_degree % 2 == 0:
                    attn_matrix = torch.bmm(attn_matrix, attn_matrix)
                else:
                    attn_matrix = torch.bmm(attn_matrix, attn_matrix_clone)
                passing_degree = passing_degree // 2

            h = torch.bmm(attn_matrix, h_across_layers)
            h = h.view(B, N, h.size(1), H)
            h = h[:, :, -1, :]  # [B, N, H] (updated x)

        out = F.log_softmax(self.out_emb(h), dim=-1)
        return out, h_cache_next
