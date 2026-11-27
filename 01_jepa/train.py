from dataclasses import asdict, dataclass

import jax
import optax

# import trackio
import wandb as trackio
from dataset import get_dataloader
from datasets import load_dataset
from einops import rearrange
from etils import epath
from flax import nnx
from jax import numpy as jnp
from jepa import JEPA, ViTEncoder, ViTPredictor
from orbax.checkpoint import v1 as ocp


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
    jepa: JEPA, head: nnx.Linear, optimiser: nnx.Optimizer, x: jax.Array, y: jax.Array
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


def make_models():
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

    return jepa, ema


if __name__ == "__main__":

    @dataclass(frozen=True)
    class Config:
        epochs: int = 200
        jepa_learning_rate: float = 1e-4
        head_learning_rate: float = 1e-3
        batch_size: int = 64
        name: str = "train-3"

    config = Config()

    run = trackio.init(
        project="jepa",
        config=asdict(config),
        name=config.name,
        resume="allow",
        id=config.name,
    )

    rngs = nnx.Rngs(params=0, masking=0, dropout=0)

    jepa, ema = make_models()
    tx = optax.adam(config.jepa_learning_rate)  # TODO: Look at adamw
    wrt = nnx.All(nnx.Param, nnx.Not(nnx.PathContains("tgt_encoder")))
    optimiser = nnx.Optimizer(jepa, tx=tx, wrt=wrt)
    cached_train_step = nnx.cached_partial(train, jepa, ema, optimiser)

    head = nnx.Linear(in_features=192, out_features=10, rngs=rngs)
    head_tx = optax.adam(config.head_learning_rate)
    head_wrt = nnx.Param
    head_optimiser = nnx.Optimizer(head, head_tx, wrt=head_wrt)
    cached_head_train_step = nnx.cached_partial(train_head, jepa, head, head_optimiser)

    def compute_model_size(model: nnx.Module):
        params = nnx.state(model, nnx.Param)
        leaves = jax.tree.leaves(params)
        return sum(x.nbytes for x in leaves) / 1e6

    print(f"encoder: {compute_model_size(jepa.ctx_encoder)} MB")
    print(f"predictor: {compute_model_size(jepa.predictor)} MB")
    print(f"total jepa: {compute_model_size(jepa)} MB")
    print(f"head: {compute_model_size(head)} MB")

    hf_dataset = load_dataset("jxie/stl10")
    j_train = hf_dataset["unlabeled"]
    h_train = hf_dataset["train"]

    j_dl, j_steps = get_dataloader(j_train, config.batch_size)
    h_dl, h_steps = get_dataloader(h_train, config.batch_size)
    j_dl_iter = iter(j_dl)
    h_dl_iter = iter(h_dl)

    policies = ocp.training.save_decision_policies
    save_decision_policy = policies.FixedIntervalPolicy(100)
    preservation_policies = ocp.training.preservation_policies
    # Avoid garbage collection on the latest 2, or every 10000 steps.
    preservation_policy = preservation_policies.AnyPreservationPolicy(
        [
            preservation_policies.LatestN(2),
            preservation_policies.EveryNSteps(1000),
        ]
    )
    root = epath.Path("/var/tmp/jepa") / config.name
    mgr = ocp.training.Checkpointer(
        root,
        save_decision_policy=save_decision_policy,  # pyrefly: ignore[bad-argument-type]
        preservation_policy=preservation_policy,  # pyrefly: ignore[bad-argument-type]
    )

    models = {
        "jepa": jepa,
        "ema": ema,
        "head": head,
        "optimiser": optimiser,
        "head_optimiser": head_optimiser,
        "rngs": rngs,
    }

    # TODO: refactor into separate checkpointing.py file
    make_state = lambda m: {
        "train_state": {
            "models": m,
        },
        "jepa_dataset": j_dl_iter,
        "head_dataset": h_dl_iter,
    }

    with mgr:
        if mgr.latest is None:
            # TODO: only run param initialiser to when no model checkpoint exists
            start_step = 0
        else:
            restored = mgr.load_checkpointables(
                mgr.latest,
                make_state(jax.eval_shape(lambda: nnx.state(models))),
            )
            nnx.update(models, restored["train_state"]["models"])
            start_step = mgr.latest.step + 1

        for step, batch in enumerate(j_dl_iter, start=start_step):
            if step >= config.epochs * j_steps:
                break

            epoch = step // j_steps
            batch_idx = step % j_steps

            image = batch["image"]

            loss, image_variance = cached_train_step(image)

            log = {
                "loss": loss.item(),
                "image_variance": image_variance.item(),
                "epoch": epoch + (batch_idx + 1) / j_steps,
            }

            h_batch = next(h_dl_iter)

            h_loss, h_accuracy = cached_head_train_step(
                h_batch["image"], h_batch["label"]
            )
            log |= {"head_loss": h_loss.item(), "head_accuracy": h_accuracy.item()}

            print(
                f"{epoch}.{batch_idx} loss={loss}, img_std={image_variance}, h_loss={h_loss}, h_acc={h_accuracy}"
            )

            run.log(log)

            mgr.save_checkpointables(
                step,
                make_state(nnx.state(models)),
                force=(step == config.epochs * j_steps - 1),
            )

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
