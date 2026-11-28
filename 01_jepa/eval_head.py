import jax
import optax
from checkpointing import initialise_or_restore, make_checkpointer
from config import TrainConfig
from dataset import get_dataloader
from datasets import load_dataset
from etils import epath
from flax import nnx
from jepa import JEPA


@nnx.jit
def train_head(
    jepa: JEPA,
    head: nnx.Module,
    optimiser: nnx.Optimizer,
    metrics: nnx.MultiMetric,
    x: jax.Array,
    y: jax.Array,
):
    embeddings, _, _ = jepa.tgt_encoder(x, keep_shape=False)  # b (h w) c
    embeddings = embeddings.mean(axis=-2)

    def compute_loss(head: nnx.Module, metrics: nnx.MultiMetric):
        logits = head(embeddings)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()
        metrics.update(values=loss, logits=logits, labels=y)
        return loss

    grads = nnx.grad(compute_loss)(head, metrics)
    optimiser.update(head, grads)


@nnx.jit
def eval_head(
    jepa: JEPA, head: nnx.Module, metrics: nnx.MultiMetric, x: jax.Array, y: jax.Array
):
    embeddings, _, _ = jepa.tgt_encoder(x, keep_shape=False)  # b (h w) c
    embeddings = embeddings.mean(axis=-2)

    logits = head(embeddings)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

    metrics.update(values=loss, logits=logits, labels=y)


if __name__ == "__main__":
    config = TrainConfig("train-3")

    step = 133_000
    batch_size = 100
    root = epath.Path("/var/tmp/jepa") / config.name
    mgr = make_checkpointer(root)

    # I should have separated head state and jepa state
    # something like jepa, jepa_training and head_training
    state, step = initialise_or_restore(mgr, config, step=step)
    state.jepa.tgt_encoder.eval()
    # we reset the head and optimiser
    rngs = nnx.Rngs(0)
    head = state.head = nnx.Linear(
        config.jepa.encoder.d_model, config.n_classes, rngs=rngs
    )
    tx = optax.adam(config.head_learning_rate)
    optimiser = state.head_optimiser = nnx.Optimizer(head, tx, wrt=nnx.Param)

    hf_dataset = load_dataset("jxie/stl10")
    h_eval = hf_dataset["test"]
    h_train = hf_dataset["train"]

    train_dl, train_steps = get_dataloader(h_train, batch_size)
    eval_dl, eval_steps = get_dataloader(h_eval, batch_size)
    train_iter = iter(train_dl)
    eval_iter = iter(eval_dl)

    metrics = nnx.MultiMetric(
        accuracy=nnx.metrics.Accuracy(), loss=nnx.metrics.Average()
    )

    cached_train_head = nnx.cached_partial(
        train_head, state.jepa, head, optimiser, metrics
    )

    cached_eval_head = eval_head = nnx.cached_partial(
        eval_head, state.jepa, head, metrics
    )

    for epoch in range(100):
        head.train()
        metrics.reset()
        for _ in range(train_steps):
            batch = next(train_iter)
            cached_train_head(batch["image"], batch["label"])
        vals = metrics.compute()
        print(epoch, "train", vals)

        head.eval()
        metrics.reset()
        for _ in range(eval_steps):
            batch = next(eval_iter)
            cached_eval_head(batch["image"], batch["label"])
        vals = metrics.compute()
        print(epoch, "val", vals)

    train_iter.close()
    eval_iter.close()
