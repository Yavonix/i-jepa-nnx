from dataclasses import dataclass


@dataclass(frozen=True)
class ViTConfig:
    d_model: int
    d_head: int
    d_ffn: int
    n_layers: int
    dropout_rate: float = 0.0


@dataclass(frozen=True)
class JEPAConfig:
    encoder: ViTConfig = ViTConfig(192, 64, 768, 12)
    predictor: ViTConfig = ViTConfig(96, 32, 384, 6)

    in_features: int = 3
    patch_size: int = 8
    ema_decay: float = 0.996

    n_predictions: int = 4
    ctx_scale: tuple[float, float] = (0.85, 1.0)
    tgt_scale: tuple[float, float] = (0.15, 0.2)
    ctx_static_size: int = 144
    tgt_static_size: int = 36


@dataclass(frozen=True)
class TrainConfig:
    name: str
    jepa: JEPAConfig = JEPAConfig()
    epochs: int = 200
    jepa_learning_rate: float = 1e-4
    head_learning_rate: float = 1e-3
    batch_size: int = 64
    n_classes: int = 10
