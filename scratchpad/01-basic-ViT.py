from flax import nnx
from flax.typing import Shape
from jax import numpy as jnp
import jax
from einops import rearrange

def softmax_cross_attention(q: jax.Array, k: jax.Array, v: jax.Array, *, is_causal = False, mask: jax.Array | None = None):
    T_q, T_k = q.shape[-3], k.shape[-3]
    d_head = q.shape[-1]

    _mask = jnp.tri(T_q, T_k, T_k-T_q, dtype=bool) if is_causal else jnp.ones((T_q, T_k), dtype=bool)
    mask = _mask if mask is None else mask & _mask

    attn_scores: jax.Array = jnp.einsum('...qhd,...khd->...hqk', q, k) / d_head ** 0.5
    attn_scores = jnp.where(mask, attn_scores, -jnp.inf)
    attn_weights = nnx.softmax(attn_scores, axis=-1)

    return jnp.einsum('...hqk,...khd->...qhd', attn_weights, v)

class MultiHeadAttention(nnx.Module):
    def __init__(self, d_model, d_head, *, rngs:nnx.Rngs):
        assert d_model % d_head == 0
        n_head = d_model // d_head

        projection = lambda : nnx.Einsum(
            '...e,...ehd->...hd',
            (d_model, n_head, d_head),
            (n_head, d_head),
            rngs=rngs
        )

        self.query = projection()
        self.key = projection()
        self.value = projection()

        self.out = nnx.Einsum(
            '...hd,hde->...e',
            (n_head, d_head, d_model),
            (d_model,),
            rngs=rngs
        )


        self.key_cache: nnx.Cache[jax.Array] | None = nnx.data(None)
        self.value_cache: nnx.Cache[jax.Array] | None = nnx.data(None)
        self.cache_index: nnx.Cache[jax.Array] | None = nnx.data(None)

    def init_cache(self, shape: Shape):
        self.key_cache = nnx.Cache(jnp.zeros(shape))
        self.value_cache = nnx.Cache(jnp.zeros(shape))
        self.cache_index = nnx.Cache(jnp.array(0))

    def __call__(self, X: jax.Array, memory: jax.Array | None = None, *, is_causal = False, mask: jax.Array | None = None, decode = False):
        if memory is None:
            memory = X

        q = self.query(X)
        k = self.key(memory)
        v = self.value(memory)

        if decode:
            assert self.key_cache is not None
            assert self.value_cache is not None
            assert self.cache_index is not None
            assert is_causal == False
            assert k.shape[-3] == 1

            (*batch, key_len, _n_head, _d_head) = self.key_cache[...].shape
            zero = jnp.array(0)
            indices = (zero,) * len(batch) + (self.cache_index[...], zero, zero)
            k = jax.lax.dynamic_update_slice(self.key_cache[...], k, indices)
            v = jax.lax.dynamic_update_slice(self.value_cache[...], v, indices)
            self.key_cache[...] = k
            self.value_cache[...] = v
            self.cache_index[...] += 1

            _mask = jnp.broadcast_to(
                jnp.arange(key_len) < self.cache_index[...],
                (1,) * len(batch) + (1, 1, key_len)
            )
            mask = _mask if mask is None else mask & _mask

        y = softmax_cross_attention(q, k, v, is_causal=is_causal, mask=mask)

        return self.out(y)

class ViT_Block(nnx.Module):
    def __init__(self, d_model, d_head, d_ffn, *, rngs: nnx.Rngs):
        self.mlp = nnx.Sequential(
            nnx.Linear(d_model, d_ffn, rngs=rngs),
            nnx.gelu,
            nnx.Linear(d_ffn, d_model, rngs=rngs)
        )
        self.mha = MultiHeadAttention(d_model, d_head, rngs=rngs)
        self.norm_1 = nnx.LayerNorm(d_model, rngs=rngs)
        self.norm_2 = nnx.LayerNorm(d_model, rngs=rngs)

    def __call__(self, x: jax.Array):
        x = self.mha(self.norm_1(x)) + x
        x = self.mlp(self.norm_2(x)) + x
        return x

class ViT(nnx.Module):
    def __init__(self, d_model, d_head, d_ffn, n_layers, in_features = 3, kernel_size = (14, 14), strides = (14, 14), *, rngs: nnx.Rngs):
        self.patch = nnx.Conv(in_features, d_model, kernel_size=kernel_size, strides=strides, padding='VALID', rngs=rngs)
        self.layers = nnx.Sequential(
            *(ViT_Block(d_model, d_head, d_ffn, rngs=rngs) for i in range(n_layers))
        )

    def __call__(self, x: jax.Array):
        # NO ROPE ON PURPOSE
        x = self.patch(x)
        h = x.shape[-3]
        x = rearrange(x, 'b h w c -> b (h w) c')
        x = self.layers(x)
        x = rearrange(x, 'b (h w) c -> b h w c', h=h)
        return x



    

