from config import TrainConfig
from etils import epath
from flax import nnx
from models import TrainState, make_train_state
from orbax.checkpoint import v1 as ocp


def make_checkpointer(root: epath.Path):
    policies = ocp.training.save_decision_policies
    save_decision_policy = policies.FixedIntervalPolicy(100)
    preservation_policies = ocp.training.preservation_policies
    # Avoid garbage collection on the latest 2, or every 1000 steps.
    preservation_policy = preservation_policies.AnyPreservationPolicy(
        [
            preservation_policies.LatestN(2),
            preservation_policies.EveryNSteps(1000),
        ]
    )

    return ocp.training.Checkpointer(
        root,
        save_decision_policy=save_decision_policy,  # pyrefly: ignore[bad-argument-type]
        preservation_policy=preservation_policy,  # pyrefly: ignore[bad-argument-type]
    )


def make_checkpointables(models: nnx.State, j_dl_iter, h_dl_iter):
    s = {
        "train_state": {
            "models": models,
        }
    }
    if j_dl_iter is not None:
        s["jepa_dataset"] = j_dl_iter
    if h_dl_iter is not None:
        s["head_dataset"] = h_dl_iter
    return s


def initialise_or_restore(
    mgr, config: TrainConfig, j_dl_iter=None, h_dl_iter=None, step: int | None = None
) -> tuple[TrainState, int]:
    def init():
        rngs = nnx.Rngs(params=0, masking=0, dropout=0)
        return make_train_state(config, rngs=rngs)

    _step = mgr.latest if step is None else step

    if _step is None:
        return init(), 0

    abstract_model = nnx.eval_shape(init)
    graphdef, abstract_state = nnx.split(abstract_model)

    restored = mgr.load_checkpointables(
        _step,
        make_checkpointables(abstract_state, j_dl_iter, h_dl_iter),
    )

    state = nnx.merge(graphdef, restored["train_state"]["models"])

    return (state, _step + 1)
