## Overview

This repo contains my practice implementations of common machine learning models.

## 01_jepa

Implementation of [I-JEPA](https://arxiv.org/abs/2301.08243) in Flax NNX. I'm using a vision transformer for both the context/target encoding models and prediction model. I've also chosen to use [MixedROPE](https://arxiv.org/abs/2403.13298) for position embedding in contrast to AxialROPE or Sinusoidal positional embedding mainly since it appears to have a modest performance improvement in vision transformers.

The implementation supports variable-sized context and target blocks using vectorised mask generation with static-sized token gathering and attention masking.

It needs a bit of a refactor to add pyrefly tensor shape type support and to simplify some of the mask handling. The focus so far has been on getting the architecture working from scratch and becoming more familiar with the underlying frameworks.