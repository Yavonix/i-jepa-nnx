from dataclasses import asdict

import jax
import optax
from checkpointing import (
    initialise_or_restore,
    make_checkpointables,
    make_checkpointer,
)
from config import TrainConfig
from dataset import get_dataloader
from datasets import load_dataset
from einops import rearrange
from etils import epath
from flax import nnx
from jax import numpy as jnp
from jepa import JEPA
from models import TrainState

# import trackio
import wandb as trackio


def compute_loss(
    jepa: JEPA,
    imgs: jax.Array,
):
    (
        tgt_patches,  # (b, h, w, d_encoder)
        predictions,  # (b, m, static_size, d_encoder)
        tgt_mask,  # bool: (b, m, h, w)
    ) = jepa(imgs)

    img_std = tgt_patches.std(axis=0).mean()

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

    return jnp.mean(loss, where=valid), img_std


@nnx.jit
def train(jepa: JEPA, ema: nnx.EMA, optimiser: nnx.Optimizer, imgs: jax.Array):
    (loss, img_std), grad = nnx.value_and_grad(
        compute_loss, argnums=nnx.DiffState(0, optimiser.wrt), has_aux=True
    )(jepa, imgs)
    optimiser.update(jepa, grad)
    ema.update(jepa.ctx_encoder)
    return loss, img_std


@nnx.jit
def train_head(
    jepa: JEPA, head: nnx.Module, optimiser: nnx.Optimizer, x: jax.Array, y: jax.Array
):
    embeddings, _, _ = jepa.tgt_encoder(x, keep_shape=False)  # b (h w) c
    embeddings = embeddings.mean(axis=-2)

    def compute_loss(head: nnx.Module):
        logits = head(embeddings)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()
        accuracy = (logits.argmax(axis=-1) == y).mean()
        return loss, accuracy

    (loss, accuracy), grads = nnx.value_and_grad(compute_loss, has_aux=True)(head)
    optimiser.update(head, grads)
    return loss, accuracy


def print_size_stats(state: TrainState):
    def compute_model_size(model: nnx.Module):
        params = nnx.state(model, nnx.Param)
        leaves = jax.tree.leaves(params)
        return sum(x.nbytes for x in leaves) / 1e6

    print(f"encoder: {compute_model_size(state.jepa.ctx_encoder)} MB")
    print(f"predictor: {compute_model_size(state.jepa.predictor)} MB")
    print(f"total jepa: {compute_model_size(state.jepa)} MB")
    print(f"head: {compute_model_size(state.head)} MB")


if __name__ == "__main__":
    config = TrainConfig("train-4")

    run = trackio.init(
        project="jepa",
        config=asdict(config),
        name=config.name,
        resume="allow",
        id=config.name,
    )

    hf_dataset = load_dataset("jxie/stl10")
    j_train = hf_dataset["unlabeled"]
    h_train = hf_dataset["train"]

    j_dl, j_steps = get_dataloader(j_train, config.batch_size)
    h_dl, h_steps = get_dataloader(h_train, config.batch_size)
    j_dl_iter = iter(j_dl)
    h_dl_iter = iter(h_dl)

    root = epath.Path("/var/tmp/jepa") / config.name
    mgr = make_checkpointer(root)

    with mgr:
        state, start_step = initialise_or_restore(mgr, config, j_dl_iter, h_dl_iter)
        print_size_stats(state)

        cached_train_step = nnx.cached_partial(
            train, state.jepa, state.ema, state.optimiser
        )

        cached_head_train_step = nnx.cached_partial(
            train_head, state.jepa, state.head, state.head_optimiser
        )

        for step, batch in enumerate(j_dl_iter, start=start_step):
            if step >= config.epochs * j_steps:
                break

            epoch = step // j_steps
            batch_idx = step % j_steps

            image = batch["image"]

            loss, image_std = cached_train_step(image)

            log = {
                "loss": loss.item(),
                "image_std": image_std.item(),
                "epoch": epoch + (batch_idx + 1) / j_steps,
            }

            h_batch = next(h_dl_iter)

            h_loss, h_accuracy = cached_head_train_step(
                h_batch["image"], h_batch["label"]
            )
            log |= {"head_loss": h_loss.item(), "head_accuracy": h_accuracy.item()}

            print(
                f"{epoch}.{batch_idx} loss={loss}, img_std={image_std}, h_loss={h_loss}, h_acc={h_accuracy}"
            )

            run.log(log)

            mgr.save_checkpointables(
                step,
                make_checkpointables(nnx.state(state), j_dl_iter, h_dl_iter),
                force=(step == config.epochs * j_steps - 1),
            )

    j_dl_iter.close()
    h_dl_iter.close()

    run.finish()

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

    # print(stats)
