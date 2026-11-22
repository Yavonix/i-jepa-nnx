from jax import numpy as jnp
import jax
from flax import nnx
from flax.typing import Shape
from einops import rearrange

def softmax_cross_attention(q: jax.Array, k: jax.Array, v: jax.Array, *, is_causal = False, mask: jax.Array | None = None):
    t_q, t_k = q.shape[-3], k.shape[-3]
    d_head = q.shape[-1]

    _mask = jnp.tri(t_q, t_k, t_k - t_q, dtype=bool) if is_causal else jnp.ones((t_q, t_k), dtype=bool)
    mask = _mask if mask is None else mask & _mask

    attn_scores = jnp.einsum('...qhd,...khd->...hqk', q, k) / d_head ** 0.5
    attn_scores = jnp.where(mask, attn_scores, -jnp.inf)
    attn_weights = nnx.softmax(attn_scores, axis=-1)

    return jnp.einsum('...hqk,...khd->...qhd', attn_weights, v)

class MultiHeadAttention(nnx.Module):
    def __init__(self, d_model: int, d_head: int, *, rngs: nnx.Rngs):
        assert d_model % d_head == 0
        n_head = d_model // d_head

        projection = lambda : nnx.Einsum(
            '...e,ehd->...hd',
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

    def __call__(self, x: jax.Array, memory: jax.Array | None = None, *, is_causal = False, decode = False, mask: jax.Array | None = None):
        if memory is None:
            memory = x

        q = self.query(x)
        k = self.key(memory)
        v = self.value(memory)

        if decode:
            assert self.key_cache is not None
            assert self.value_cache is not None
            assert self.cache_index is not None
            assert k.shape[-3] == 1
            assert is_causal is False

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

            mask = _mask if mask is None else _mask & mask

        y = softmax_cross_attention(q, k, v, is_causal=is_causal, mask=mask)

        return self.out(y)

def RoPE(x: jax.Array, pos: jax.Array | None = None, freqs: jax.Array | None = None):
    seq_len, d_head = x.shape[-2:]
    d_2 = x.shape[-1] // 2

    a = x[..., :d_2]
    b = x[..., d_2:]

    pos = jnp.arange(seq_len) if pos is None else pos

    freqs = 10_000 ** -jnp.linspace(0, 1, d_2, endpoint=False) if freqs is None else freqs
    freqs_outer = jnp.einsum('p,f->pf', pos, freqs)

    sin = jnp.sin(freqs_outer)
    sin = jnp.concat((sin, sin), axis=-1)

    cos = jnp.cos(freqs_outer)
    cos = jnp.concat((cos, cos), axis=-1)

    return cos * jnp.concat((a, b), axis=-1) + sin * jnp.concat((-b, a), axis=-1)

class ViT_Block(nnx.Module):
    def __init__(self, d_model, d_head, d_ffn, *, rngs: nnx.Rngs):
        self.mha = MultiHeadAttention(d_model, d_head, rngs=rngs)
        self.mlp = nnx.Sequential(
            nnx.Linear(d_model, d_ffn, rngs=rngs),
            nnx.gelu,
            nnx.Linear(d_ffn, d_model, rngs=rngs)
        )
        self.norm_1 = nnx.LayerNorm(d_model, rngs=rngs)
        self.norm_2 = nnx.LayerNorm(d_model, rngs=rngs)

    def __call__(self, x: jax.Array):
        x += self.mha(self.norm_1(x))
        x += self.mlp(self.norm_2(x))
        return x

class ViT(nnx.Module):
    def __init__(self, d_model, d_head, d_ffn, n_layers, in_features, kernel_size = (14, 14), strides = (14, 14), *, rngs: nnx.Rngs):
        n_head = d_model // d_head
        
        self.patch = nnx.Conv(in_features, d_model, kernel_size, strides, padding='VALID', rngs=rngs)
        self.layers = nnx.Sequential(
            *(ViT_Block(d_model, d_head, d_ffn, rngs=rngs) for _ in range(n_layers))
        )

        self.freqs_row, self.freqs_col = self.init_mixed_freqs(d_head, n_head, rngs=rngs)

    def init_mixed_freqs(self, d_head: int, n_head: int, *, rngs: nnx.Rngs, theta=10.0):
        assert d_head % 4 == 0

        mag = theta ** (-jnp.arange(0, d_head, 4) / d_head)

        angles = rngs.params.uniform((n_head, 1)) * 2 * jnp.pi

        freqs_row = jnp.concatenate((
            mag * jnp.cos(angles),
            -mag * jnp.sin(angles)
        ), axis=-1)

        freqs_col = jnp.concatenate((
            mag * jnp.sin(angles),
            mag * jnp.cos(angles)
        ), axis=-1)

        return nnx.Param(freqs_row), nnx.Param(freqs_col)

    def __call__(self, x: jax.Array):
        x = self.patch(x)
        h = x.shape[-3]
        w = x.shape[-2]
        x = rearrange(x, 'b h w c -> b (h w) c')

        row = jnp.repeat(jnp.arange(h), w)
        col = jnp.tile(jnp.arange(w), h)

        x = RoPE(x, row, self.freqs_row[...].flatten())
        x = RoPE(x, col, self.freqs_col[...].flatten())

        x = self.layers(x)
        x = rearrange(x, 'b (h w) c -> b h w c', h=h)
        return x


