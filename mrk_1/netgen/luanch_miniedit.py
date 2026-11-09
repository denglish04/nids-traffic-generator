#!/usr/bin/env python3
"""Launch MiniEdit and auto-load a .mn topology.

Usage (run as root; -E keeps DISPLAY for the GUI):
    sudo -E python3 launch_miniedit.py topo_gen.mn
    sudo -E python3 launch_miniedit.py topo_gen.mn /path/to/miniedit.py

If MiniEdit can't be imported from an installed mininet, pass the path to
miniedit.py as the second argument (or set the MINIEDIT env var).
"""
import importlib.util
import os
import sys

if len(sys.argv) < 2:
    sys.exit(__doc__)

topo = os.path.abspath(sys.argv[1])
if not os.path.exists(topo):
    sys.exit(f"Topology file not found: {topo}")

# Locate MiniEdit
try:
    from mininet.examples import miniedit
except ImportError:
    path = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("MINIEDIT")
    if not path:
        sys.exit("Could not import mininet.examples.miniedit; "
                 "pass the path to miniedit.py as the 2nd argument.")
    spec = importlib.util.spec_from_file_location("miniedit", path)
    miniedit = importlib.util.module_from_spec(spec)
    sys.modules["miniedit"] = miniedit
    spec.loader.exec_module(miniedit)

from mininet.log import setLogLevel

# Make MiniEdit's "File -> Open" read our file instead of showing a dialog.
dialog = getattr(miniedit, "tkFileDialog", None)
if dialog is None:
    sys.exit("This MiniEdit version has no tkFileDialog; use File -> Open manually.")
dialog.askopenfile = lambda *a, **kw: open(topo)

setLogLevel("info")
app = miniedit.MiniEdit()
app.after(500, app.loadTopology)  # trigger the Open action once the window is up
app.mainloop()