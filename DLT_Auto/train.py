import warnings
import engine
from sklearn.exceptions import ConvergenceWarning
from isolated import pool


def run(d, records, forward):
    try:
        with warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always", ConvergenceWarning)
            result = engine.evaluate(d, records, forward)
    finally:
        pool.close()
    result["meta"]["convergence_warnings"] = sum(issubclass(w.category, ConvergenceWarning) for w in log)
    result["meta"]["warnings"] = sorted(set(str(w.message) for w in log))
    print("前后区计算完毕，开始核对 21 项历史评分。",flush=True)
    return result
