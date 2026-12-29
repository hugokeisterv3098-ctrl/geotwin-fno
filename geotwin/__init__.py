"""GeoTwin-FNO | offline synthetic geothermal laboratory."""
import os
from pathlib import Path

__version__ = "2.0.0"
ROOT = Path(__file__).resolve().parent.parent
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplcache"))
