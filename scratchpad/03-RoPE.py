import jax
from jax import numpy as jnp

def RoPE(x: jax.Array):

    # b t e
    t = x.shape[-2]
    d_2 = x.shape[-1] // 2

    a = x[...,:d_2]
    b = x[...,d_2:]

    freqs = 10_000 ** -jnp.linspace(0, 1, d_2, endpoint=False)
    freqs_outer = jnp.einsum('p,f->pf', jnp.arange(t), freqs)

    sin = jnp.sin(freqs_outer)
    sin = jnp.concat((sin, sin), axis=-1)

    cos = jnp.cos(freqs_outer)
    cos = jnp.concat((cos, cos), axis=-1)

    return cos * jnp.concat((a,b), axis=-1) + sin * jnp.concat((-b, a), axis=-1)