# Copyright 2026 AlQuraishi Laboratory
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run OpenStructure's compare-structures action without rounding its scores.

The action rounds every score it writes (lDDT, TM-score, RMSD, DockQ, GDT, ...)
to 3 decimals, and OpenStructure's DockQ implementation also rounds DockQ,
iRMSD and LRMSD before the action sees them, which hides differences smaller
than 0.0005. This runs the installed action unchanged except that both
roundings are disabled. Usage, with the same arguments as
`ost compare-structures`:

    ost ost_compare_structures_unrounded.py -m model.cif -r ref.cif ...
"""

import inspect
import math
import os
import sys

from ost.mol.alg import dockq

ACTION = os.path.join(os.environ["OST_EXEC_DIR"], "ost-compare-structures")


def _unrounded_or_none(num, decimals=3):
    """The action's _RoundOrNone without the rounding: None for missing/NaN/inf."""
    if num is None or math.isnan(num) or math.isinf(num):
        return None
    return num


def _no_round(number, ndigits=None):
    return number


def main():
    # DockQ() returns round(..., 3) for DockQ, iRMSD and LRMSD; a module-level
    # `round` shadows the builtin for the functions defined in that module.
    if "round(" not in inspect.getsource(dockq):
        raise RuntimeError(f"{dockq.__file__} no longer calls round(); check this patch is still needed")
    dockq.round = _no_round
    with open(ACTION) as f:
        code = compile(f.read(), ACTION, "exec")
    # `ost` runs scripts in a namespace preloaded with OpenStructure names
    # (e.g. LogScript), which the action uses without importing.
    action_globals = {**globals(), "__name__": "ost_compare_structures", "__file__": ACTION}
    exec(code, action_globals)
    for name in ("_RoundOrNone", "_Main"):
        if name not in action_globals:
            raise RuntimeError(f"{ACTION} has no {name}; this OpenStructure version is not supported")
    action_globals["_RoundOrNone"] = _unrounded_or_none
    sys.argv = [ACTION, *sys.argv[1:]]
    action_globals["_Main"]()


if __name__ == "__main__":
    main()
