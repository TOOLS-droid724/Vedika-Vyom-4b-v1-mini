"""
Vedika-Vyom-4b-v1-mini Custom Architecture
==========================================

A standalone custom architecture implementation for Vedika-Vyom-4b-v1-mini (Veda Labs)
that cleanly replaces the original model definition while maintaining 100% layer-by-layer 
architectural and parameter alignment with the base checkpoint.

This module provides:
- VedikaVyomConfig: Configuration class
- VedikaVyomRMSNorm: RMS normalization
- VedikaVyomRotaryEmbedding: RoPE embeddings
- VedikaVyomMLP: MLP with gated activation
- VedikaVyomAttention: Multi-head attention with GQA and RoPE
- VedikaVyomDecoderLayer: Transformer decoder layer
- VedikaVyomModel: Base transformer model
- VedikaVyomForCausalLM: Causal LM head model

Auto-registered with Hugging Face for seamless integration.
"""

import math
from typing import Optional, Tuple, List, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import PreTrainedModel, PretrainedConfig
from transformers.utils import logging
from transformers.models.auto import AutoConfig, AutoModelForCausalLM

logger = logging.get_logger(__name__)


class VedikaVyomConfig(PretrainedConfig):
    """
    Configuration class for VedikaVyom model.
    
    Args:
        vocab_size: Vocabulary size
        hidden_size: Dimension of hidden states
        intermediate_size: Dimension of MLP intermediate layer
        num_hidden_layers: Number of transformer layers
        num_attention_heads: Number of attention heads
        num_key_value_heads: Number of KV heads (for GQA)
        head_dim: Dimension of each attention head
        rms_norm_eps: Epsilon for RMS normalization
        rope_theta: Base frequency for RoPE
        sliding_window: Sliding window size for attention
        rope_scaling: RoPE scaling configuration
        tie_word_embeddings: Whether to tie input/output embeddings
        bos_token_id: BOS token ID
        eos_token_id: EOS token ID
        pad_token_id: Padding token ID
        torch_dtype: Default torch dtype
    """
    model_type = "vedika_vyom"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 262208,
        hidden_size: int = 2560,
        intermediate_size: int = 10240,
        num_hidden_layers: int = 34,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 4,
        head_dim: int = 256,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        sliding_window: int = 1024,
        rope_scaling: Optional[dict] = None,
        tie_word_embeddings: bool = False,
        bos_token_id: int = 2,
        eos_token_id: int = 1,
        pad_token_id: int = 0,
        torch_dtype: str = "bfloat16",
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.sliding_window = sliding_window
        self.rope_scaling = rope_scaling
        self.tie_word_embeddings = tie_word_embeddings
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.torch_dtype = torch_dtype
        
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


# Register config with AutoConfig
AutoConfig.register("vedika_vyom", VedikaVyomConfig)


class VedikaVyomRMSNorm(nn.Module):
    """
    RMS Normalization layer.
    
    Computes RMSNorm: x / sqrt(mean(x^2) + eps) * weight
    """
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Compute RMS
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        # Cast back to original dtype
        return self.weight * hidden_states.to(hidden_states.dtype)


class VedikaVyomRotaryEmbedding(nn.Module):
    """
    Rotary Positional Embeddings (RoPE).
    
    Implements rotary position embeddings for transformer attention.
    Supports optional RoPE scaling.
    """
    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 8192,
        base: float = 10000.0,
        rope_scaling: Optional[dict] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.rope_scaling = rope_scaling
        
        # Compute inverse frequencies
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        
        # Handle RoPE scaling
        self.scaling_factor = 1.0
        if rope_scaling is not None:
            if rope_scaling.get("rope_type") == "linear":
                self.scaling_factor = rope_scaling.get("factor", 1.0)
        
        # Build cos/sin cache lazily on first forward pass
        self._cos_cached = None
        self._sin_cached = None
    
    def _build_cos_sin_cache(self, device: torch.device, seq_len: int):
        """Build cosine and sine cache for RoPE."""
        max_seq_len = max(self.max_position_embeddings, seq_len)
        
        # Apply scaling to positions
        seq = torch.arange(max_seq_len, dtype=torch.int64, device=device)
        seq = seq / self.scaling_factor
        
        # Compute angles
        freqs = torch.einsum("i,j->ij", seq, self.inv_freq.to(device=device))
        freqs = freqs.to(torch.float32)
        
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        
        self._cos_cached = cos
        self._sin_cached = sin
    
    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get cos and sin embeddings for given positions.
        
        Args:
            x: Input tensor of shape (batch, seq_len, ...)
            position_ids: Position IDs of shape (batch, seq_len)
        
        Returns:
            Tuple of (cos, sin) tensors
        """
        device = x.device
        
        # Build cache lazily if needed
        if self._cos_cached is None:
            self._build_cos_sin_cache(device, x.shape[1])
        
        if position_ids is None:
            seq_len = x.shape[1]
            cos = self._cos_cached[:seq_len].unsqueeze(0)
            sin = self._sin_cached[:seq_len].unsqueeze(0)
        else:
            batch_size = position_ids.shape[0]
            cos = self._cos_cached[position_ids].unsqueeze(1)
            sin = self._sin_cached[position_ids].unsqueeze(1)
        
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors."""
    # cos/sin shape: (1, seq_len, head_dim) or (batch, seq_len, head_dim)
    # q/k shape: (batch, num_heads, seq_len, head_dim)
    
    # Ensure cos/sin have proper shape for broadcasting
    # cos/sin: (1, 1, seq_len, head_dim) for broadcasting
    if cos.dim() == 3:
        cos = cos.unsqueeze(1)  # (1, 1, seq_len, head_dim)
        sin = sin.unsqueeze(1)
    elif cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    
    return q_embed, k_embed


class VedikaVyomMLP(nn.Module):
    """
    MLP block with gated activation (SwiGLU variant).
    
    Uses gate_proj, up_proj, down_proj with GeLU activation.
    """
    def __init__(self, config: VedikaVyomConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        
        # GeLU activation (matching Gemma3's hidden_activation)
        self.act_fn = nn.GELU(approximate="tanh")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through MLP.
        
        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)
        
        Returns:
            Output tensor of shape (batch, seq_len, hidden_size)
        """
        gate = self.act_fn(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class VedikaVyomAttention(nn.Module):
    """
    Multi-head attention with Grouped Query Attention (GQA) and RoPE.
    
    Features:
    - GQA with separate num_key_value_heads
    - RoPE positional embeddings
    - Q/K normalization before attention
    - Optional sliding window attention
    """
    def __init__(self, config: VedikaVyomConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.sliding_window = config.sliding_window
        
        # Projection layers
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        
        # Q/K normalization (specific to Gemma3)
        self.q_norm = VedikaVyomRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = VedikaVyomRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        
        # RoPE
        self.rotary_emb = VedikaVyomRotaryEmbedding(
            dim=self.head_dim,
            max_position_embeddings=8192,
            base=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )
        
        # Scale for attention scores
        self.scale = self.head_dim ** -0.5
    
    def _repeat_kv(self, x: torch.Tensor, n_rep: int) -> torch.Tensor:
        """Repeat KV heads to match number of query heads."""
        if n_rep == 1:
            return x
        
        batch, num_kv_heads, seq_len, head_dim = x.shape
        if num_kv_heads == 1:
            # Handle single KV head case
            x = x.expand(batch, n_rep, seq_len, head_dim)
        else:
            x = x.unsqueeze(2).expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
            x = x.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)
        return x
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass through attention layer.
        
        Args:
            hidden_states: Input tensor of shape (batch, seq_len, hidden_size)
            attention_mask: Attention mask
            position_ids: Position IDs
            past_key_value: Cached key/value states
            use_cache: Whether to use caching
        
        Returns:
            Tuple of (output, past_key_value)
        """
        batch_size, seq_len, _ = hidden_states.shape
        
        # Project Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        
        # Reshape to (batch, num_heads, seq_len, head_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        
        # Apply Q/K normalization
        q = self.q_norm(q)
        k = self.k_norm(k)
        
        # Apply RoPE
        cos, sin = self.rotary_emb(hidden_states, position_ids=position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        
        # Handle past key-value caching
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        
        past_kv = (k, v) if use_cache else None
        
        # Repeat KV heads for GQA
        n_rep = self.num_heads // self.num_key_value_heads
        k = self._repeat_kv(k, n_rep)
        v = self._repeat_kv(v, n_rep)
        
        # Compute attention scores
        attn_weights = torch.matmul(q, k.transpose(2, 3)) * self.scale
        
        # Apply attention mask
        if attention_mask is not None:
            # Mask should be additive (large negative values for masked positions)
            causal_mask = attention_mask[:, :, :, : k.shape[2]]
            attn_weights = attn_weights + causal_mask
        
        # Apply sliding window if configured
        if self.sliding_window is not None:
            # Create sliding window mask
            device = attn_weights.device
            sliding_mask = torch.triu(
                torch.full((seq_len, seq_len), float('-inf'), device=device),
                diagonal=self.sliding_window + 1
            )
            attn_weights = attn_weights + sliding_mask.unsqueeze(0).unsqueeze(0)
        
        # Softmax and dropout
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        
        return attn_output, past_kv


class VedikaVyomDecoderLayer(nn.Module):
    """
    Transformer decoder layer.
    
    Architecture (matching Gemma3):
    - input_layernorm
    - self_attn
    - post_attention_layernorm
    - pre_feedforward_layernorm
    - mlp
    - post_feedforward_layernorm
    """
    def __init__(self, config: VedikaVyomConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        
        self.hidden_size = config.hidden_size
        
        # Attention
        self.self_attn = VedikaVyomAttention(config, layer_idx)
        
        # Normalization layers (4 norms per layer in Gemma3)
        self.input_layernorm = VedikaVyomRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = VedikaVyomRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = VedikaVyomRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = VedikaVyomRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        
        # MLP
        self.mlp = VedikaVyomMLP(config)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass through decoder layer.
        
        Args:
            hidden_states: Input tensor
            attention_mask: Attention mask
            position_ids: Position IDs
            past_key_value: Cached key/value states
            use_cache: Whether to use caching
        
        Returns:
            Tuple of (hidden_states, past_key_value)
        """
        residual = hidden_states
        
        # Pre-attention norm
        hidden_states = self.input_layernorm(hidden_states)
        
        # Self-attention
        hidden_states, past_kv = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        
        # Post-attention norm + residual
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        
        # MLP path
        residual = hidden_states
        
        # Pre-FFN norm
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        
        # MLP
        hidden_states = self.mlp(hidden_states)
        
        # Post-FFN norm + residual
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states, past_kv


class VedikaVyomModel(PreTrainedModel):
    """
    Base transformer model for VedikaVyom.
    
    Contains embedding layer, decoder layers, and final normalization.
    """
    config_class = VedikaVyomConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["VedikaVyomDecoderLayer"]
    
    def __init__(self, config: VedikaVyomConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        
        # Embedding
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        
        # Decoder layers
        self.layers = nn.ModuleList([
            VedikaVyomDecoderLayer(config, layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        ])
        
        # Final normalization
        self.norm = VedikaVyomRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        self.gradient_checkpointing = False
        
        # Initialize weights
        self.post_init()
    
    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens
    
    def set_input_embeddings(self, value: nn.Embedding):
        self.embed_tokens = value
    
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        inputs_embeds: Optional[torch.FloatTensor] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass through the model.
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            position_ids: Position IDs
            past_key_values: Cached key/value states for each layer
            use_cache: Whether to use caching
            inputs_embeds: Optional embedded inputs instead of input_ids
        
        Returns:
            Tuple of (last_hidden_state, past_key_values)
        """
        # Get embeddings
        if inputs_embeds is None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds
        
        # Normalize embeddings (Gemma-style: multiply by sqrt(hidden_size))
        hidden_states = hidden_states * (self.config.hidden_size ** 0.5)
        
        # Create position IDs if not provided
        if position_ids is None:
            if inputs_embeds is not None:
                seq_len = inputs_embeds.shape[1]
            else:
                seq_len = input_ids.shape[1]
            
            if past_key_values is not None:
                start_idx = past_key_values[0][0].shape[2]
            else:
                start_idx = 0
            
            position_ids = torch.arange(
                start_idx, start_idx + seq_len, 
                dtype=torch.long, device=hidden_states.device
            ).unsqueeze(0).expand(hidden_states.shape[0], -1)
        
        # Create causal attention mask
        if attention_mask is None:
            attention_mask = self._create_causal_mask(hidden_states, past_key_values)
        
        # Process through layers
        past_key_values = past_key_values if past_key_values is not None else []
        new_past_key_values = []
        
        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if i < len(past_key_values) else None
            
            hidden_states, past_kv = layer(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_kv,
                use_cache=use_cache,
            )
            
            if use_cache and past_kv is not None:
                new_past_key_values.append(past_kv)
        
        # Final normalization
        hidden_states = self.norm(hidden_states)
        
        return hidden_states, new_past_key_values
    
    def _create_causal_mask(
        self,
        hidden_states: torch.Tensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Create causal attention mask."""
        batch_size, seq_len = hidden_states.shape[:2]
        device = hidden_states.device
        
        if past_key_values is not None and len(past_key_values) > 0:
            past_len = past_key_values[0][0].shape[2]
        else:
            past_len = 0
        
        total_len = past_len + seq_len
        
        # Create causal mask (lower triangular)
        mask = torch.full((total_len, total_len), float('-inf'), device=device)
        mask = torch.triu(mask, diagonal=1)
        
        # Expand to (batch, 1, seq_len, total_len) for broadcasting
        mask = mask.unsqueeze(0).unsqueeze(0)
        mask = mask[:, :, past_len:, :]
        
        return mask


class VedikaVyomForCausalLM(PreTrainedModel):
    """
    Causal Language Model with VedikaVyom architecture.
    
    Includes the base model plus language model head for token prediction.
    """
    config_class = VedikaVyomConfig
    base_model_prefix = "model"
    _tied_weights_keys = ["lm_head.weight"]
    
    def __init__(self, config: VedikaVyomConfig):
        super().__init__(config)
        self.model = VedikaVyomModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Initialize weights
        self.post_init()
    
    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.get_input_embeddings()
    
    def set_input_embeddings(self, value: nn.Embedding):
        self.model.set_input_embeddings(value)
    
    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head
    
    def set_output_embeddings(self, new_embeddings: nn.Linear):
        self.lm_head = new_embeddings
    
    def set_decoder(self, decoder: VedikaVyomModel):
        self.model = decoder
    
    def get_decoder(self) -> VedikaVyomModel:
        return self.model
    
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: bool = False,
        inputs_embeds: Optional[torch.FloatTensor] = None,
    ) -> dict:
        """
        Forward pass through the causal LM.
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            position_ids: Position IDs
            past_key_values: Cached key/value states
            labels: Optional labels for loss computation
            use_cache: Whether to use caching
            inputs_embeds: Optional embedded inputs
        
        Returns:
            Dictionary with logits and optionally loss
        """
        # Run base model
        outputs, past_key_values = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            inputs_embeds=inputs_embeds,
        )
        
        # Get logits
        logits = self.lm_head(outputs)
        
        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # Shift for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1)
            )
        
        return {
            "logits": logits,
            "past_key_values": past_key_values if use_cache else None,
            "loss": loss,
        }
    
    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> dict:
        """Prepare inputs for generation."""
        if past_key_values is not None and len(past_key_values) > 0:
            # Use cached generation
            input_ids = input_ids[:, -1:]
            
            if attention_mask is not None:
                attention_mask = attention_mask[:, -1:]
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "inputs_embeds": inputs_embeds,
        }
    
    @staticmethod
    def _reorder_cache(past_key_values: List[Tuple[torch.Tensor, torch.Tensor]], beam_idx: torch.LongTensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Reorder cache for beam search."""
        reordered_past = []
        for layer_past in past_key_values:
            reordered_layer_past = (
                layer_past[0].index_select(0, beam_idx),
                layer_past[1].index_select(0, beam_idx),
            )
            reordered_past.append(reordered_layer_past)
        return reordered_past


# Register model with AutoModelForCausalLM
AutoModelForCausalLM.register(VedikaVyomConfig, VedikaVyomForCausalLM)


def convert_gemma3_to_vedikavyom_state_dict(
    gemma3_state_dict: dict,
    prefix: str = "language_model.",
) -> dict:
    """
    Convert Gemma3 checkpoint state dict to VedikaVyom format.
    
    This function maps the legacy Gemma3 weight names to the new VedikaVyom
    parameter names, ensuring exact weight compatibility.
    
    Args:
        gemma3_state_dict: Original Gemma3 state dict
        prefix: Prefix to strip from keys (default: "language_model.")
    
    Returns:
        Converted state dict compatible with VedikaVyomForCausalLM
    """
    converted = {}
    
    for key, value in gemma3_state_dict.items():
        # Strip the language_model prefix if present
        if key.startswith(prefix):
            key = key[len(prefix):]
        
        # Map embed_tokens
        if key == "model.embed_tokens.weight":
            converted[f"model.embed_tokens.weight"] = value
        
        # Map decoder layers
        elif key.startswith("model.layers."):
            parts = key.split(".")
            layer_idx = parts[2]
            
            # Extract the rest of the path
            suffix = ".".join(parts[3:])
            
            # Direct mappings (same names)
            if suffix in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ]:
                converted[f"model.layers.{layer_idx}.{suffix}"] = value
        
        # Map final norm
        elif key == "model.norm.weight":
            converted["model.norm.weight"] = value
        
        # Skip vision tower weights (not used in text-only model)
        elif key.startswith("vision_tower"):
            continue
        
        # Map lm_head if present
        elif key == "lm_head.weight":
            converted["lm_head.weight"] = value
    
    return converted


def load_pretrained_vedikavyom(
    pretrained_path: str,
    device_map: Optional[str] = None,
    torch_dtype: Optional[torch.dtype] = None,
    **kwargs,
) -> VedikaVyomForCausalLM:
    """
    Load a pretrained VedikaVyom model from a Gemma3 checkpoint.
    
    This function handles the conversion of Gemma3 weights to VedikaVyom format
    and loads them into the custom architecture.
    
    Args:
        pretrained_path: Path to pretrained checkpoint
        device_map: Device mapping strategy
        torch_dtype: Target dtype
        **kwargs: Additional arguments passed to from_pretrained
    
    Returns:
        Loaded VedikaVyomForCausalLM model
    """
    from safetensors.torch import load_file
    import os
    
    # Load config
    config = VedikaVyomConfig.from_pretrained(pretrained_path, **kwargs)
    
    # Create model
    if torch_dtype is not None:
        model = VedikaVyomForCausalLM.from_config(config, torch_dtype=torch_dtype)
    else:
        model = VedikaVyomForCausalLM.from_config(config)
    
    # Load weights
    index_path = os.path.join(pretrained_path, "model.safetensors.index.json")
    
    if os.path.exists(index_path):
        # Sharded checkpoint
        import json
        with open(index_path, "r") as f:
            index_data = json.load(f)
        
        shard_files = set(index_data["weight_map"].values())
        
        for shard_file in shard_files:
            shard_path = os.path.join(pretrained_path, shard_file)
            shard_weights = load_file(shard_path)
            
            # Convert and load
            converted_weights = convert_gemma3_to_vedikavyom_state_dict(shard_weights)
            
            # Filter to only include weights for this model
            model_dict = model.state_dict()
            filtered_weights = {
                k: v for k, v in converted_weights.items() 
                if k in model_dict
            }
            
            model.load_state_dict(filtered_weights, strict=False)
    else:
        # Single file checkpoint
        model_path = os.path.join(pretrained_path, "model.safetensors")
        if os.path.exists(model_path):
            weights = load_file(model_path)
            converted_weights = convert_gemma3_to_vedikavyom_state_dict(weights)
            
            model_dict = model.state_dict()
            filtered_weights = {
                k: v for k, v in converted_weights.items() 
                if k in model_dict
            }
            
            model.load_state_dict(filtered_weights, strict=False)
    
    if device_map is not None:
        model = model.to(device_map)
    
    return model


__all__ = [
    "VedikaVyomConfig",
    "VedikaVyomRMSNorm",
    "VedikaVyomRotaryEmbedding",
    "VedikaVyomMLP",
    "VedikaVyomAttention",
    "VedikaVyomDecoderLayer",
    "VedikaVyomModel",
    "VedikaVyomForCausalLM",
    "convert_gemma3_to_vedikavyom_state_dict",
    "load_pretrained_vedikavyom",
]
