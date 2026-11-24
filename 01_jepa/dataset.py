import grain
import numpy as np
from datasets import load_dataset
import jax


def get_dataloader():
    hf_dataset = load_dataset("jxie/stl10")
    hf_train = hf_dataset["unlabeled"]
    print(hf_train)

    ds = (
        grain.MapDataset.source(hf_train)  # pyrefly: ignore[bad-argument-type]
        .seed(42)
        .shuffle()
        .map(lambda r: {"image": np.asarray(r["image"], dtype=np.float32) / 255.0})
        .batch(128, drop_remainder=True)
        .to_iter_dataset()
    )

    # ds = grain.experimental.device_put(
    #     ds=ds,
    #     device=jax.devices()[0],
    #     cpu_buffer_size=4,
    #     device_buffer_size=2,
    # )

    print(next(iter(ds))["image"].shape)


if __name__ == "__main__":
    k = get_dataloader()
