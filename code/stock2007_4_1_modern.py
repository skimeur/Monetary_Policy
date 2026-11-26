# ============================================================
# Stock & Watson (2007) replication, updated with FRED GDPDEF.
# Thin wrapper: runs stock2007_4_1.py in its --fred mode so that the
# original-data and FRED versions share one corrected implementation.
# ============================================================
import os
import runpy
import sys

sys.argv = [sys.argv[0], "--fred"]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stock2007_4_1.py"), run_name="__main__")
