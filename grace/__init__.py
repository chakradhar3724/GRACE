"""GRACE core: shared sliding-window pipeline with a cheap head on every window and the
expensive proxy refinement only where selected. MMSeg integration lives in grace.segmentor
(imported explicitly, since it needs mmseg and the ProxyCLIP checkout)."""
from .pipeline import WindowPipeline, WindowResult  # noqa: F401
from .policies import make_policy  # noqa: F401
