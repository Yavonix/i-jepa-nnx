from __future__ import annotations
import functools

import jax
from einops import pack, rearrange
from flax import nnx
from jax import Array
from jax import numpy as jnp
from shape_extensions import Int, IntTuple, IntVar


class MixedRope[NHead: IntVar, HeadDim: IntVar](nnx.Module):
    def __init__(
        self, n_head: Int[NHead], d_head: Int[HeadDim], theta=100, *, rngs: nnx.Rngs
    ):
        # see https://github.com/naver-ai/rope-vit/blob/48d8df50250056a837672609bf764d80fb545869/models/vit_rope.py#L24

        d_4 = d_head // 4

        mag: Array[[HeadDim // 4]] = theta ** -jnp.linspace(
            0, 1, d_4, endpoint=False
        )  # all heads same mags
        alpha = jax.random.uniform(rngs.params(), (n_head,)) * 2 * jnp.pi

        # for each magnitude we cover two independent spatial directions
        alpha = jnp.stack([alpha, alpha + jnp.pi / 2], axis=-1)

        cos = jnp.cos(alpha)
        sin = jnp.sin(alpha)

        freqs_row = jnp.einsum("hd,m->hdm", cos, mag)
        freqs_col = jnp.einsum("hd,m->hdm", sin, mag)

        freqs_row = rearrange(freqs_row, "h d m -> h (d m)")
        freqs_col = rearrange(freqs_col, "h d m -> h (d m)")

        # row = m1*cos(α), m2*cos(α), ..., m1*cos(α + π/2), m2*cos(α + π/2), ...
        # col = m1*sin(α), m2*sin(α), ..., m1*sin(α + π/2), m2*sin(α + π/2), ...

        # h x f x a (row.col)
        self.freqs = nnx.Param(jnp.stack([freqs_row, freqs_col], axis=-1))

    def __call__(self, x: jax.Array, input_positions: jax.Array):
        """
        x:   (..., patches, heads, d_head)
        pos: (..., patches, 2)  # row, col
        """
        d_2 = x.shape[-1] // 2
        a = x[..., :d_2]
        b = x[..., d_2:]

        # a (axis) 0: row, 1: col
        # B, P, H, D//2
        freqs_outer = jnp.einsum("...pa,hfa->...phf", input_positions, self.freqs[...])

        cos = jnp.cos(freqs_outer)
        sin = jnp.sin(freqs_outer)

        return jnp.concat((cos, cos), axis=-1) * jnp.concat(
            (a, b), axis=-1
        ) + jnp.concat((sin, sin), axis=-1) * jnp.concat((-b, a), axis=-1)


def attention_with_mixed_rope(query, key, value, *, rope, input_positions, **kwargs):
    query = rope(query, input_positions)
    key = rope(key, input_positions)

    return nnx.dot_product_attention(query, key, value, **kwargs)


class ViT_Block(nnx.Module):
    def __init__(self, d_model, d_head, d_ffn, dropout_rate: float, *, rngs: nnx.Rngs):
        n_heads = d_model // d_head

        self.rope = MixedRope(n_heads, d_head, rngs=rngs)

        self.mha = nnx.MultiHeadAttention(
            num_heads=n_heads,
            in_features=d_model,
            dropout_rate=dropout_rate,
            rngs=rngs,
            #
            # attention_fn=functools.partial(attention_with_mixed_rope, rope=self.rope)
            # when nnx splits the model it treats the entire object returned by functools.partial as static
            # meaning it is unable to track any object references within the functools.partial
            # meaning nnx.merge operations will reuse the original static partial object pointing to the wrong self.rope
            #
            # to resolve this we must use a pytree-compatible equivalent that can be traversed like jax.tree_util.Partial
            #
            # note by default jax.tree_util.Partial is treated as static, to force traversal we annotate with nnx.data
            # nnx.is_data(jax.tree_util.Partial(lambda k: k, 1)) # false
            #
            attention_fn=nnx.data(
                jax.tree_util.Partial(attention_with_mixed_rope, rope=self.rope)
            ),
            decode=False,
        )

        self.mlp = nnx.Sequential(
            nnx.Linear(d_model, d_ffn, rngs=rngs),
            nnx.gelu,
            nnx.Dropout(dropout_rate, rngs=rngs),
            nnx.Linear(d_ffn, d_model, rngs=rngs),
            nnx.Dropout(dropout_rate, rngs=rngs),
        )

        self.ln_1 = nnx.LayerNorm(d_model, rngs=rngs)
        self.ln_2 = nnx.LayerNorm(d_model, rngs=rngs)

    def __call__(
        self, x: jax.Array, input_positions: jax.Array, mask: jax.Array | None = None
    ):
        x += self.mha(self.ln_1(x), input_positions=input_positions, mask=mask)
        x += self.mlp(self.ln_2(x))
        return x


class ViTEncoder(nnx.Module):
    def __init__(
        self,
        d_model: int = 768,
        d_head: int = 64,
        d_ffn: int = 3072,
        n_layers: int = 12,
        in_features: int = 3,
        patch_size: int = 16,
        dropout_rate: float = 0.1,
        *,
        rngs: nnx.Rngs,
    ):
        self.patch = nnx.Conv(
            in_features,
            d_model,
            (patch_size, patch_size),
            (patch_size, patch_size),
            padding="VALID",
            rngs=rngs,
        )

        self.patch_size = patch_size

        self.dropout = nnx.Dropout(dropout_rate, rngs=rngs)

        self.encoder = nnx.Sequential(
            *(
                ViT_Block(d_model, d_head, d_ffn, dropout_rate, rngs=rngs)
                for _ in range(n_layers)
            )
        )

        self.norm = nnx.LayerNorm(d_model, rngs=rngs)

    def __call__(
        self,
        img: jax.Array,
        mask: jax.Array | None = None,
        static_size: int | None = None,
        keep_shape=False,
    ):
        """
        mask:   (batch, h, w)
        """
        x = self.patch(img)
        x = self.dropout(x)

        h, w = x.shape[-3:-1]

        if mask is None:
            x = rearrange(x, "b h w c -> b (h w) c")
            input_positions = rearrange(
                jnp.mgrid[0:h, 0:w], "dim row col -> (row col) dim"
            )
            _mask = None
        else:
            assert static_size is not None
            assert keep_shape is False
            actual_size = jax.vmap(lambda k: jnp.count_nonzero(k))(mask)

            def apply_mask(x, k):
                idx = jnp.nonzero(k, size=static_size)
                return idx, x[idx]

            idx, x = jax.vmap(apply_mask)(x, mask)
            input_positions = rearrange(jnp.array(idx), "coord b n -> b n coord")
            _mask = (
                jnp.arange(static_size)[None, None, None, :]
                < actual_size[:, None, None, None]
            )  # (B 1 1 N)

        x = self.encoder(x, input_positions=input_positions, mask=_mask)
        x = rearrange(x, "b (h w) c -> b h w c", h=h) if keep_shape else x
        x = self.norm(x)
        return x, input_positions, _mask


class ViTPredictor(nnx.Module):
    def __init__(
        self,
        d_model: int,
        d_head: int,
        d_ffn: int,
        d_encoder: int,
        n_layers: int = 12,
        dropout_rate: float = 0.1,
        *,
        rngs: nnx.Rngs,
    ):
        self.tgt_patch = nnx.Param(jnp.zeros((d_model,)))

        self.encoder = nnx.Sequential(
            *(
                ViT_Block(d_model, d_head, d_ffn, dropout_rate, rngs=rngs)
                for _ in range(n_layers)
            )
        )

        self.norm = nnx.LayerNorm(d_model, rngs=rngs)

        self.project_in = nnx.Linear(d_encoder, d_model, rngs=rngs)
        self.project_out = nnx.Linear(d_model, d_encoder, rngs=rngs)

    def __call__(
        self,
        ctx_patches: Array,  # (b, n_ctx, e)
        ctx_pos: Array,  # (b, n_ctx, 2)
        ctx_attn_mask: Array,  # (b, 1, 1, kv)
        tgt_mask: Array,  # (b, m, h, w)
        static_size: int,
    ) -> Array:
        ctx_patches = self.project_in(ctx_patches)

        (*b, m_tgt, h, w) = tgt_mask.shape

        tgt_patches = jnp.broadcast_to(
            self.tgt_patch[...],
            (*b, m_tgt, static_size, ctx_patches.shape[-1]),
        )  # b m static_size d_model

        idx = jax.vmap(lambda k: jnp.nonzero(k, size=static_size))(
            rearrange(tgt_mask, "b m h w -> (b m) h w")
        )  # 2 (b m) static_size
        tgt_pos = rearrange(
            jnp.array(idx),
            "coord (b m) static_size -> b m static_size coord",
            m=m_tgt,
        )  # b m static_size coord

        assert static_size is not None
        actual_size = jnp.count_nonzero(tgt_mask, axis=(-2, -1))  # b m
        _mask = (
            jnp.arange(static_size)[None, None, None, None, :]
            < actual_size[..., None, None, None]
        )  # (B M 1 1 N)

        rebroadcast = lambda k: jnp.broadcast_to(
            k[:, None, ...],
            (*b, m_tgt, *k.shape[1:]),
        )

        ctx_patches = rebroadcast(ctx_patches)
        ctx_pos = rebroadcast(ctx_pos)
        ctx_attn_mask = rebroadcast(ctx_attn_mask)

        x = jnp.concat((ctx_patches, tgt_patches), axis=-2)
        pos = jnp.concat((ctx_pos, tgt_pos), axis=-2)
        mask = jnp.concat((ctx_attn_mask, _mask), axis=-1)

        x = self.encoder(x, input_positions=pos, mask=mask)
        x = self.norm(x)
        return self.project_out(
            x[..., -static_size:, :]
        )  # (b, m, static_size, d_encoder)


class JEPA(nnx.Module):
    def __init__(
        self,
        ctx_encoder: ViTEncoder,
        tgt_encoder: ViTEncoder,
        predictor: ViTPredictor,
        n_predictions=4,
        ctx_scale=(0.85, 1),
        tgt_scale=(0.05, 0.1),
        ctx_static_size=192,  # (224/16) ** 2 = 196
        tgt_static_size=24,
        *,
        rngs: nnx.Rngs,
    ):
        self.ctx_encoder = ctx_encoder
        self.tgt_encoder = tgt_encoder
        self.predictor = predictor

        self.rngs = rngs

        self.n_predictions = n_predictions
        self.ctx_scale = ctx_scale
        self.tgt_scale = tgt_scale
        self.ctx_static_size = ctx_static_size
        self.tgt_static_size = tgt_static_size

    @staticmethod
    def make_random_patch(
        ph,
        pw,
        b,
        M: int = 4,
        scale=(0.15, 0.2),
        aspect_ratio: tuple[float, float] = (0.75, 1.5),
        *,
        rngs: nnx.Rngs,
    ) -> jax.Array:
        s = rngs.masking.uniform((b, M), minval=scale[0], maxval=scale[1])
        ar = rngs.masking.uniform(
            (b, M), minval=aspect_ratio[0], maxval=aspect_ratio[1]
        )

        A_patch = ph * pw * s

        w = jnp.sqrt(A_patch * ar)
        h = w / ar

        x = rngs.masking.uniform((b, M), maxval=jnp.array(pw) - w)
        y = rngs.masking.uniform((b, M), maxval=jnp.array(ph) - h)

        r = lambda k: k.round().astype(int)
        h, w = r(h), r(w)
        x, y = r(x), r(y)

        rows = jnp.arange(ph)[None, None, :, None]
        cols = jnp.arange(pw)[None, None, None, :]

        return (
            (rows >= y[..., None, None])
            & (rows < (y + h)[..., None, None])
            & (cols >= x[..., None, None])
            & (cols < (x + w)[..., None, None])
        )

    def __call__(self, imgs: jax.Array):
        b = imgs.shape[0]
        h = imgs.shape[1] // self.ctx_encoder.patch_size
        w = imgs.shape[2] // self.ctx_encoder.patch_size

        ctx = self.make_random_patch(
            h, w, b, 1, scale=self.ctx_scale, aspect_ratio=(1, 1), rngs=self.rngs
        ).squeeze(-3)
        tgt = self.make_random_patch(
            h, w, b, self.n_predictions, scale=self.tgt_scale, rngs=self.rngs
        )

        ctx = jnp.where(jnp.any((tgt), axis=-3), False, ctx)  # remove tgt from ctx

        ctx_patches, ctx_pos, ctx_attn_mask = self.ctx_encoder(
            imgs, ctx, static_size=self.ctx_static_size
        )
        assert ctx_attn_mask is not None

        predictions = self.predictor(
            ctx_patches, ctx_pos, ctx_attn_mask, tgt, static_size=self.tgt_static_size
        )

        tgt_patches, _, _ = jax.lax.stop_gradient(
            self.tgt_encoder(imgs, keep_shape=True)
        )

        return tgt_patches, predictions, tgt
