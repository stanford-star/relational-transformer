import numpy as np
import sklearn.metrics as M


def softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def metric_for(task_type: str, labels, preds) -> tuple[str, float]:
    if task_type == "reg":
        return "mae", float(M.mean_absolute_error(labels, preds))
    if task_type == "mclf":
        p = np.asarray(preds, dtype=np.float64)
        if (
            p.min() < -1e-5
            or p.max() > 1.0 + 1e-5
            or np.abs(p.sum(axis=-1) - 1.0).max() > 1e-3
        ):
            p = softmax(p)
        p = np.clip(p, 0.0, 1.0)
        y = np.asarray(labels, dtype=np.int64)
        valid = (y >= 0) & (y < p.shape[1])
        return "log_loss", float(
            M.log_loss(y[valid], p[valid], labels=list(range(p.shape[1])))
        )
    return "roc_auc", float(M.roc_auc_score((labels > 0).astype(int), preds))
