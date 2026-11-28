import optax
from config import JEPAConfig, TrainConfig
from flax import nnx
from jepa import JEPA, ViTEncoder, ViTPredictor


class TrainState(nnx.Module):
    def __init__(
        self,
        jepa: JEPA,
        ema: nnx.EMA,
        head: nnx.Module,
        optimiser: nnx.Optimizer,
        head_optimiser: nnx.Optimizer,
        rngs: nnx.Rngs,
    ):
        self.jepa = jepa
        self.ema = ema
        self.head = head
        self.optimiser = optimiser
        self.head_optimiser = head_optimiser
        self.rngs = rngs


def make_jepa(config: JEPAConfig, rngs: nnx.Rngs):
    ctx_encoder = ViTEncoder(
        d_model=config.encoder.d_model,
        d_head=config.encoder.d_head,
        d_ffn=config.encoder.d_ffn,
        n_layers=config.encoder.n_layers,
        in_features=config.in_features,
        patch_size=config.patch_size,
        dropout_rate=config.encoder.dropout_rate,
        rngs=rngs,
    )

    ema = nnx.EMA(ctx_encoder, decay=config.ema_decay, only=nnx.Param)
    tgt_encoder = ema.apply_to(ctx_encoder)

    predictor = ViTPredictor(
        d_model=config.predictor.d_model,
        d_head=config.predictor.d_head,
        d_ffn=config.predictor.d_ffn,
        n_layers=config.predictor.n_layers,
        dropout_rate=config.predictor.dropout_rate,
        d_encoder=config.encoder.d_model,
        rngs=rngs,
    )

    jepa = JEPA(
        ctx_encoder=ctx_encoder,
        tgt_encoder=tgt_encoder,
        predictor=predictor,
        n_predictions=config.n_predictions,
        ctx_scale=config.ctx_scale,
        tgt_scale=config.tgt_scale,
        ctx_static_size=config.ctx_static_size,
        tgt_static_size=config.tgt_static_size,
        rngs=rngs,
    )

    return jepa, ema


def make_train_state(config: TrainConfig, *, rngs: nnx.Rngs):

    jepa, ema = make_jepa(config.jepa, rngs)
    tx = optax.adam(config.jepa_learning_rate)  # TODO: Look at adamw
    wrt = nnx.All(nnx.Param, nnx.Not(nnx.PathContains("tgt_encoder")))
    optimiser = nnx.Optimizer(jepa, tx=tx, wrt=wrt)

    head = nnx.Linear(
        in_features=config.jepa.encoder.d_model,
        out_features=config.n_classes,
        rngs=rngs,
    )
    head_tx = optax.adam(config.head_learning_rate)
    head_wrt = nnx.Param
    head_optimiser = nnx.Optimizer(head, head_tx, wrt=head_wrt)

    state = TrainState(
        jepa=jepa,
        ema=ema,
        head=head,
        optimiser=optimiser,
        head_optimiser=head_optimiser,
        rngs=rngs,
    )

    return state
