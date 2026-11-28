## Overview

This repo contains my own end-to-end implementation of I-JEPA in JAX and Flax NNX.

[I-JEPA](https://arxiv.org/abs/2301.08243) is a self-supervised learning architecture that learns visual representations by predicting the latent representations of masked image regions from their surrounding context, rather than reconstructing pixels.

My implementation follows the original I-JEPA paper, with some modifications including learnable mixed 2D rotary positional embeddings, a different training configuration and static-shape spatial masking for compatibility with JAX's compilation model.

## Architecture

Joint-embedding predictive architectures operate by predicting some latent target given some latent context. This differs from joint-embedding architectures (like DINO) which aim to produce the same latent given two differing views of the same object.

In the case of I-JEPA we have two embedding models (typically two transformers) to produce a context embedding and target embedding. We also have a prediction model (also typically a transformer) that predicts the target embedding given the context embedding. The target embedding model is self-derived from the context embedding model using an exponential moving average of its weights.

For training and evaluation I used ViT-Tiny as the encoder and an extra-lightweight ViT (96-dim, 6 layers) as the predictor.

![alt text](src/media/arch.png)

The masking strategy used is similar to that of the original I-JEPA paper.

For each target patch the aspect ratio and area scale is uniformly sampled from (0.75, 1.5) and (0.15, 0.2) respectively.

For each context patch the area scale is uniformly sampled from (0.85, 1.0) and the aspect ratio is fixed as 1.0. Any overlapping target patches are then removed from the context patc.

For any given image, we produce 4 target masks and 1 context mask. The masks are applied after the convolution in the encoder transformer. Because the scale is randomly sampled, this will produce context and target patches of varying sizes. To make this behaviour compatible with the fixed array lengths required by jax we enforce a max token count following masking (see `static_size` in the `ViTPredictor` and `ViTEncoder`). Since `static_size` may exceed the target patch size or context patch size, a mask is also used in the attention operation.

The following image shows some example context and target patches. Columns one and seven show the source image. The context and four target patches are then shown immediately to the right.

![alt text](src/media/patch_examples.png)

Unlike the original I-JEPA implementation, positional information is incorporated through rotary transformations of queries and keys rather than additive positional embeddings. See the paper [MixedROPE](https://arxiv.org/abs/2403.13298).

The rotational frequencies are randomly initialised in orthogonal directions as is demonstrated in [NAVER's RoPE-ViT reference](https://github.com/naver-ai/rope-vit/blob/48d8df50250056a837672609bf764d80fb545869/models/vit_rope.py). The frequencies are also learnable.

## Training

The model was pretrained on the unlabellel subset of STL-10. The context encoder and predictor were jointly optimised using a masked L2 loss between the predicted and target representations. The target encoder was updated using an exponential moving average of the context encoder parameters.

To monitor representation quality throughout pretraining, a linear classification head was trained concurrently on mean-pooled embeddings from the target encoder using the labelled subset of STL-10.

Charts viewable on [coreweave](https://forge.coreweave.com/wandb/yavonix/jepa/reports/ViT-Tiny-Jepa-Run--VmlldzoxODM3Mzk0Ng?accessToken=ah0m41avlaaiodi70h1sps3je2kd75k5gtg5t7jcpiku57edx7f957yfgwemmlxb).

![alt text](src/media/vit-tiny.png)

## Downstream Evaluation

Following 85 epochs (step 133000) of self-supervised pretraining, the target encoder was frozen and a newly initialised linear classification head was trained for 100 epochs on mean-pooled embeddings using the labelled STL-10 training split. Validation accuracy was evaluated on the STL-10 test split.

| Model | Train Accuracy (%) | Validation Accuracy (%) |
| --- | --- | --- |
| ViT-Tiny w/ linear head | 64.8 | 59.2 |

## Model Configuration

| Parameter  | Encoder | Predictor |
| --- | --- | --- |
| Embedding dimension      | 192       | 96        |
| Attention heads          | 3         | 3         |
| Attention head dimension | 64        | 32        |
| FFN dimension            | 768       | 384       |
| Transformer layers       | 12        | 6         |
| Dropout                  | 0         | 0         |
|                          |           |           |
| **Pretraining parameter**| **Value** |           |
| Image resolution         | 96 x 96   |           |
| Patch size               | 8 x 8     |           |
| Tokens per image         | 144       |           |
| Target regions           | 4         |           |
| Context sampling scale   | 0.85-1.0  |           |
| Target sampling scale    | 0.15-0.20 |           |
| EMA decay                | 0.996     |           |
| Optimiser                | Adam      |           |
| Learning rate            | 1e-4      |           |
| Batch size               | 64        |           |