"""Optional offline comparison. No robot, broker, SLAM runtime or viewer startup."""
from ._prepare import iter_images, prepare
from ._score import score
from ._tracking import convert, tracking
from ._evaluation import evaluate

__all__ = ["prepare", "iter_images", "convert", "tracking", "evaluate", "score"]
