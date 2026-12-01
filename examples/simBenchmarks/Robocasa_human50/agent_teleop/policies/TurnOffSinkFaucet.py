import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("_sink_stove_common", Path(__file__).with_name("_sink_stove_common.py"))
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)


def run(api):
    C.sink_handle(api, turn_on=False)
