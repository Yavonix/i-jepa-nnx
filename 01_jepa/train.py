import jax
import optax
from dataset import get_dataloader
from einops import rearrange
from flax import nnx
from jax import numpy as jnp
from jepa import JEPA, ViTEncoder, ViTPredictor


def compute_loss(
    jepa: JEPA,
    imgs: jax.Array,
):
    (
        tgt_patches,  # (b, h, w, d_encoder)
        predictions,  # (b, m, static_size, d_encoder)
        tgt_mask,  # bool: (b, m, h, w)
    ) = jepa(imgs)

    img_variance = tgt_patches.std(axis=0).mean()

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

    return jnp.mean(loss, where=valid), img_variance


@nnx.jit
def train(jepa: JEPA, ema: nnx.EMA, optimiser: nnx.Optimizer, imgs: jax.Array):
    (loss, img_variance), grad = nnx.value_and_grad(
        compute_loss, argnums=nnx.DiffState(0, optimiser.wrt), has_aux=True
    )(jepa, imgs)
    optimiser.update(jepa, grad)
    ema.update(jepa.ctx_encoder)
    return loss, img_variance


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

    def compute_model_size(model: nnx.Module):
        params = nnx.state(model, nnx.Param)
        leaves = jax.tree.leaves(params)
        return sum(x.nbytes for x in leaves) / 1024**2

    # TODO: Look at adamw
    tx = optax.adam(1e-4)
    wrt = nnx.All(nnx.Param, nnx.Not(nnx.PathContains("tgt_encoder")))
    optimiser = nnx.Optimizer(jepa, tx=tx, wrt=wrt)

    print(f"encoder: {compute_model_size(ctx_encoder)} MB")
    print(f"predictor: {compute_model_size(predictor)} MB")
    print(f"total jepa: {compute_model_size(jepa)} MB")

    dataloader = get_dataloader()

    # compiled = train.lower(
    #     jepa, ema, optimiser, next(iter(dataloader))["image"]
    # ).compile()
    # stats: Any = compiled.memory_analysis()

    # total = (
    #     stats.argument_size_in_bytes
    #     + stats.output_size_in_bytes
    #     + stats.temp_size_in_bytes
    #     - stats.alias_size_in_bytes
    # )

    # print(f"estimated memory requirement: {total / 1024**3:.2f} GiB")

    cached_train_step = nnx.cached_partial(train, jepa, ema, optimiser)

    # print(stats)

    n_epochs = 100

    for epoch in range(n_epochs):
        for batch_idx, batch in enumerate(dataloader):
            image = batch["image"]

            loss, image_variance = cached_train_step(image)

            print(f"{epoch}.{batch_idx} loss={loss}, img_variance={image_variance}")
