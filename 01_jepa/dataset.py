import grain
import jax
import numpy as np
from datasets import Dataset, load_dataset


def get_dataloader(ds: Dataset, batch_size=64):
    has_label = "label" in ds.features

    map_ds = (
        grain.MapDataset.source(ds)  # pyrefly: ignore[bad-argument-type]
        .seed(42)
        .shuffle()
        .map(
            lambda r: {
                "image": np.asarray(r["image"], dtype=np.float32) / 255.0,
                **({"label": r["label"]} if has_label else {}),
            }
        )
        .batch(batch_size, drop_remainder=True)
        .repeat()
    )

    steps_per_epoch = len(ds) // batch_size

    iter_ds = map_ds.to_iter_dataset()

    iter_ds = grain.experimental.device_put(
        ds=iter_ds,
        device=jax.devices()[0],
        cpu_buffer_size=4,
        device_buffer_size=2,
    )

    return iter_ds, steps_per_epoch


if __name__ == "__main__":
    hf_dataset = load_dataset("jxie/stl10")
    # hf_jepa_train = hf_dataset["unlabeled"]
    hf_head_train = hf_dataset["unlabeled"]
    ds, steps = get_dataloader(hf_head_train, 64)
    print(steps)
    # print(next(iter(ds)))
