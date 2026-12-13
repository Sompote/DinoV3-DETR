"""Route RF-DETR's batched Hungarian matching to SciPy (CPU) instead of Triton.

Why: the lab container has no C compiler and no Python headers, so Triton cannot build its CUDA driver stub
("Failed to find C compiler"). torch_linear_assignment (shipped by torch-hungarian==0.1.0rc0) picks Triton for any
sm_80+ CUDA tensor and only falls back to SciPy when `triton` is not importable. This shim makes its own
eligibility check `_cuda_uses_triton()` return False, so the package's built-in fallback runs: the cost matrix is
copied to the CPU, solved with scipy.optimize.linear_sum_assignment, and the result moved back to the GPU.
Results are the exact optimal assignment either way (same objective), only the solver location differs.

No repository or venv file is modified: the patch is applied in-process by configs/train_coco_seg.py.
It also times every solve and logs the cumulative share of wall time spent in it (prefix [matcher-shim]).
"""
import time

import torch_linear_assignment
import torch_linear_assignment.assignment as _tla

_STATS = {"calls": 0, "problems": 0, "seconds": 0.0, "t0": time.time(), "last_log": time.time()}


def install(log_every_s: float = 300.0) -> None:
    _tla._cuda_uses_triton = lambda cost: False  # package falls back to its SciPy CPU path
    original = _tla.batch_linear_assignment

    def timed(cost):
        start = time.perf_counter()
        out = original(cost)  # includes the GPU->CPU copy (an implicit sync) and the copy back
        _STATS["seconds"] += time.perf_counter() - start
        _STATS["calls"] += 1
        _STATS["problems"] += int(cost.shape[0])
        now = time.time()
        if now - _STATS["last_log"] >= log_every_s:
            _STATS["last_log"] = now
            wall = now - _STATS["t0"]
            print(
                f"[matcher-shim] calls={_STATS['calls']} problems={_STATS['problems']} "
                f"scipy_s={_STATS['seconds']:.1f} wall_s={wall:.0f} share={100 * _STATS['seconds'] / wall:.2f}% "
                f"ms_per_call={1000 * _STATS['seconds'] / _STATS['calls']:.2f}",
                flush=True,
            )
        return out

    # rfdetr.models._assignment calls `torch_linear_assignment.batch_linear_assignment(...)` at call time.
    torch_linear_assignment.batch_linear_assignment = timed
    _tla.batch_linear_assignment = timed
    print("[matcher-shim] installed: Hungarian matching uses SciPy on CPU (Triton disabled)", flush=True)
