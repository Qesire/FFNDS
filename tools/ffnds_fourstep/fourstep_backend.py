"""BF16 wide8192 for serialized four-step Wan2.2 I2V inference."""
from contextlib import contextmanager


DEFAULT_VARIANT = "wide8192"
PRIMARY_VARIANTS = (DEFAULT_VARIANT,)
TILE_ROWS = 8192


def make_port(scope, variant=DEFAULT_VARIANT):
    """Install the measured hit and direct anchor write on the frozen port."""
    if variant != DEFAULT_VARIANT:
        raise ValueError(f"Expected {DEFAULT_VARIANT!r}, got {variant!r}")

    import exact_port
    from fourstep_hit import make_hit

    # The checkpoint names this resident layout "fast512". Its source guard
    # requires that internal label even after we replace the hit function.
    inner = exact_port.make_port(scope, "fast512")
    inner.hit_prepared = make_hit(TILE_ROWS, reuse_base=True)
    return _FourStepPort(inner)


class _FourStepPort:
    variant = DEFAULT_VARIANT

    def __init__(self, inner):
        self.inner = inner
        self.anchor_stats = {}

    @property
    def counters(self):
        stats = dict(self.inner.counters)
        stats.update(variant=self.variant, tile_rows=TILE_ROWS,
                     anchor_direct=self.anchor_stats.get("applied", 0),
                     anchor_fallback=self.anchor_stats.get("fallback", 0))
        return stats

    def bind(self, owner, transformer_sha):
        return self.inner.bind(owner, transformer_sha)

    @contextmanager
    def trajectory(self):
        from fourstep_anchor import bind_anchor
        with self.inner.trajectory():
            self.anchor_stats = {}
            with bind_anchor(self.inner, self.anchor_stats):
                yield self
