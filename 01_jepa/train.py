import optax
from jepa import ViTEncoder, ViTPredictor, JEPA
from flax import nnx
import jax
from jax import numpy as jnp
from einops import rearrange, repeat


def compute_loss(
    jepa: JEPA,
    imgs: jax.Array,
):
    (
        tgt_patches,  # (b, h, w, d_encoder)
        predictions,  # (b, m, static_size, d_encoder)
        tgt_mask,  # bool: (b, m, h, w)
    ) = jepa(imgs)

    b = tgt_patches.shape[0]
    static_size = predictions.shape[-2]
    m_tgt = tgt_mask.shape[-3]

    idx = jax.vmap(lambda k: jnp.nonzero(k, size=static_size))(
        rearrange(tgt_mask, "b m h w -> (b m) h w")
    )  # 2 (b m) static_size
    idx = rearrange(
        jnp.array(idx),
        "coord (b m) static_size -> coord b m static_size",
        m=m_tgt,
    )  # coord b m static_size

    tgt_patches = tgt_patches[
        jnp.arange(b)[:, None, None], *idx
    ]  # b m static_size d_encoder

    actual_size = jnp.count_nonzero(tgt_mask, axis=(-2, -1))  # (b, m)

    valid = jnp.arange(static_size) < actual_size[..., None]  # (b, m, t)

    loss = optax.l2_loss(predictions, tgt_patches).mean(axis=-1)  # (b, m, t)

    return jnp.mean(loss, where=valid)


@nnx.jit
def train(jepa: JEPA, imgs: jax.Array, ema: nnx.EMA, optimiser: nnx.Optimizer):
    loss, grad = nnx.value_and_grad(
        compute_loss, argnums=nnx.DiffState(0, optimiser.wrt)
    )(jepa, imgs)
    optimiser.update(jepa, grad)
    ema.update(jepa.ctx_encoder)
    return loss


if __name__ == "__main__":
    rngs = nnx.Rngs(params=0, masking=0, dropout=0)

    ctx_encoder = ViTEncoder(
        d_model=192,
        d_head=64,
        d_ffn=768,
        n_layers=12,
        in_features=3,
        patch_size=8,
        dropout_rate=0.0,
        rngs=rngs,
    )

    ema = nnx.EMA(ctx_encoder, decay=0.996, only=nnx.Param)
    tgt_encoder = ema.apply_to(ctx_encoder)

    predictor = ViTPredictor(
        d_model=96,
        d_head=32,
        d_ffn=384,
        n_layers=6,
        dropout_rate=0.0,
        d_encoder=192,
        rngs=rngs,
    )

    jepa = JEPA(
        ctx_encoder=ctx_encoder,
        tgt_encoder=tgt_encoder,
        predictor=predictor,
        n_predictions=4,
        ctx_scale=(0.85, 1.0),
        tgt_scale=(0.15, 0.2),
        ctx_static_size=144,
        tgt_static_size=36,
        rngs=rngs,
    )

    # TODO: Look at adamw
    tx = optax.adam(1e-4)
    wrt = nnx.All(nnx.Param, nnx.Not(nnx.PathContains("tgt_encoder")))
    optimiser = nnx.Optimizer(jepa, tx=tx, wrt=wrt)
