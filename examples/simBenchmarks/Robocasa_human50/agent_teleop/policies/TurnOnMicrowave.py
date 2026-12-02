"""TurnOnMicrowave: poke the start button with a closed, horizontal gripper, then retreat (see _drawer_mw_common.py)."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("_drawer_mw_common", Path(__file__).with_name("_drawer_mw_common.py"))
M = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(M)


def run(api):
    M.press(api, "start_button", want_on=True)
