# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import torch
import torch.nn as nn
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Mlp
from timm.layers import AttentionRope, RotaryEmbeddingCat # or similar from your library
from torch.utils.checkpoint import checkpoint

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################
class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations.
    """
    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes, hidden_size)
        self.num_classes = num_classes

    def forward(self, labels):
        embeddings = self.embedding_table(labels)
        return embeddings


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


#################################################################################
#                                 Core Simple Model                                #
#################################################################################

class SimpleBlock(nn.Module):
    """
    A Simple block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, rope, num_in_context, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = AttentionRope(hidden_size, num_heads=num_heads, num_prefix_tokens=num_in_context, qkv_bias=True, qk_norm=True, norm_layer=nn.RMSNorm, **block_kwargs)
        self.norm2 = nn.RMSNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=lambda: nn.SiLU(), drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )
        self.rope = rope
        self.num_in_context = num_in_context


    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        rot_embeddings = self.rope.get_embed()
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=rot_embeddings)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of Simple.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class Simple(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        num_classes=1000,
        num_in_context=16,
        num_style_tokens=64,
        gradient_checkpointing = False,
        prev_velocity = False
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.num_in_context = num_in_context
        self.gradient_checkpointing = gradient_checkpointing
        self.prev_velocity = prev_velocity

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        if prev_velocity:
            self.v_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size)
        self.in_context_embedder = nn.Parameter(torch.zeros(1, num_in_context, hidden_size), requires_grad=True)
        self.condition_projector = nn.Linear(hidden_size, num_in_context*hidden_size)
        self.style_embeddings = nn.Embedding(num_style_tokens, hidden_size)
        num_patches = self.x_embedder.num_patches
        
        self.rope = RotaryEmbeddingCat(
            dim=hidden_size // num_heads, # RoPE is applied per head
            feat_shape=[input_size // patch_size, input_size // patch_size],
        )

        num_in_context_blocks = num_in_context
        if prev_velocity: 
            num_in_context_blocks += num_patches
        self.blocks = nn.ModuleList([
            SimpleBlock(hidden_size, num_heads, self.rope, num_in_context_blocks, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)
        
        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        if self.prev_velocity:
            w_v = self.v_embedder.proj.weight.data
            nn.init.xavier_uniform_(w_v.view([w_v.shape[0], -1]))
            nn.init.constant_(self.v_embedder.proj.bias, 0)

        # Initialize in-context token embeddings:
        nn.init.normal_(self.in_context_embedder, std=0.02)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        
        # Initialize style embedding weights
        nn.init.normal_(self.style_embeddings.weight, std=0.02)
                
        # Zero-out adaLN modulation layers in Simple blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        
        hidden_size = self.final_layer.linear.in_features
        std_dev = 1.0 / math.sqrt(hidden_size)
        nn.init.normal_(self.final_layer.linear.weight, mean=0.0, std=std_dev)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, y, prev_velocity=None, styles=32):
        """
        Forward pass of Simple.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)        
        t: (N,) single value of class
        y: (N,) single value of class
        """                
        x = self.x_embedder(x)                                          # (N, T, D), where T = H * W / patch_size ** 2
        t = self.t_embedder(t)
        y = self.y_embedder(y)                                          # (N, D)
        c = t + y                                                       # (N, D)
        indices = torch.randint(0, self.style_embeddings.num_embeddings, (x.shape[0], styles), device=x.device)  # shape: (32,)
        random_embeddings = self.style_embeddings(indices)
        c += torch.sum(random_embeddings, dim=1)
        projected_c = self.condition_projector(c)                       # (N,16*D)
        projected_c = projected_c.reshape(x.shape[0], self.num_in_context, -1) # (N,16,D)
        context_tokens = projected_c + self.in_context_embedder         # (N,16,D)
        

        if prev_velocity is not None and self.prev_velocity:
            v_tokens = self.v_embedder(prev_velocity)                       # (N, T, D)          
            x = torch.cat([context_tokens, v_tokens, x], dim=1)             # (N, 16+T+T, D)
        else:
            x = torch.cat([context_tokens, x], dim = 1)                     # (N,16+T,D)

        for block in self.blocks:
            if self.gradient_checkpointing:
                x = checkpoint(block, x, c, use_reentrant=False)
            else:
                x = block(x, c)                 # (N, T+16, D)

        remove_tokens = self.num_in_context + (self.x_embedder.num_patches if prev_velocity is not None and self.prev_velocity else 0)
        x = x[:, remove_tokens:, :]       # (N, T+16, D) -> (N,T,D)
        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)                   # (N, out_channels, H, W)
        return x

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

#################################################################################
#                                   Simple Configs                                  #
#################################################################################

def Simple_XL_2(**kwargs):
    return Simple(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def Simple_XL_4(**kwargs):
    return Simple(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)

def Simple_XL_8(**kwargs):
    return Simple(depth=28, hidden_size=1152, patch_size=8, num_heads=16, **kwargs)

def Simple_L_2(**kwargs):
    return Simple(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def Simple_L_4(**kwargs):
    return Simple(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)

def Simple_L_8(**kwargs):
    return Simple(depth=24, hidden_size=1024, patch_size=8, num_heads=16, **kwargs)

def Simple_B_2(**kwargs):
    return Simple(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def Simple_B_4(**kwargs):
    return Simple(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)

def Simple_B_8(**kwargs):
    return Simple(depth=12, hidden_size=768, patch_size=8, num_heads=12, **kwargs)

def Simple_S_2(**kwargs):
    return Simple(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def Simple_S_4(**kwargs):
    return Simple(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)

def Simple_S_8(**kwargs):
    return Simple(depth=12, hidden_size=384, patch_size=8, num_heads=6, **kwargs)

def Simple_XS_2(**kwargs):
    return Simple(depth=8, hidden_size=256, patch_size=2, num_heads=4, **kwargs)

def Simple_XS_4(**kwargs):
    return Simple(depth=8, hidden_size=256, patch_size=4, num_heads=4, **kwargs)

def Simple_XS_6(**kwargs):
    return Simple(depth=8, hidden_size=256, patch_size=6, num_heads=4, **kwargs)

def Simple_XXS_2(**kwargs):
    return Simple(depth=2, hidden_size=256, patch_size=2, num_heads=4, **kwargs)

def Simple_XXS_4(**kwargs):
    return Simple(depth=2, hidden_size=256, patch_size=4, num_heads=4, **kwargs)

def Simple_XXS_6(**kwargs):
    return Simple(depth=2, hidden_size=256, patch_size=6, num_heads=4, **kwargs)

Simple_models = {
    'Simple-XL/2': Simple_XL_2,  'Simple-XL/4': Simple_XL_4,  'Simple-XL/8': Simple_XL_8,
    'Simple-L/2':  Simple_L_2,   'Simple-L/4':  Simple_L_4,   'Simple-L/8':  Simple_L_8,
    'Simple-B/2':  Simple_B_2,   'Simple-B/4':  Simple_B_4,   'Simple-B/8':  Simple_B_8,
    'Simple-S/2':  Simple_S_2,   'Simple-S/4':  Simple_S_4,   'Simple-S/8':  Simple_S_8,
    'Simple-XS/2': Simple_XS_2, 'Simple-XS/4': Simple_XS_4, 'Simple-XS/6': Simple_XS_6,
    'Simple-XXS/2': Simple_XXS_2, 'Simple-XXS/4': Simple_XXS_4, 'Simple-XXS/6': Simple_XXS_6,
}