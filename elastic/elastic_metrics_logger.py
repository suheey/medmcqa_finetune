"""
ElasticMetricsLogger — Elastic Block-Pruning 전용 CSV/JSON 로거

CSV 파일:
  step_metrics.csv   - step별 ce_loss, sparsity_loss, total_loss, lr, n_active_dims
  mask_stats.csv     - layer별 mask 통계 (N steps마다)
  eval_metrics.csv   - epoch별 eval_loss, eval_acc, n_active_dims

JSON 파일:
  epoch_masks/epoch_{N:.1f}.json - 매 epoch 끝 전체 mask 값 스냅샷
  mask_final.json                - 최종 mask 값
"""
import csv
import json
import os
import time


class ElasticMetricsLogger:
    def __init__(self, output_dir, local_rank=0):
        self.local_rank = local_rank
        if self.local_rank != 0:
            return

        self.metrics_dir = os.path.join(output_dir, "elastic_metrics")
        self.masks_dir = os.path.join(self.metrics_dir, "epoch_masks")
        os.makedirs(self.metrics_dir, exist_ok=True)
        os.makedirs(self.masks_dir, exist_ok=True)

        self._step_f, self.step_writer = self._open_csv(
            "step_metrics.csv",
            ["step", "epoch", "ce_loss", "sparsity_loss", "total_loss",
             "learning_rate", "grad_norm", "n_active_dims_total", "timestamp"],
        )
        self._mask_f, self.mask_writer = self._open_csv(
            "mask_stats.csv",
            ["step", "epoch", "layer_idx",
             "mask_mean", "mask_max", "mask_min", "mask_std",
             "n_active", "n_dead", "pct_active", "n_groups"],
        )
        self._eval_f, self.eval_writer = self._open_csv(
            "eval_metrics.csv",
            ["epoch", "step", "eval_loss", "eval_acc",
             "n_active_dims_total", "n_active_per_layer"],
        )

    def _open_csv(self, name, headers):
        path = os.path.join(self.metrics_dir, name)
        f = open(path, "w", newline="", buffering=1)
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        return f, writer

    # ── step 로그 ─────────────────────────────────────────────────────────────
    def log_step(self, step, epoch, ce_loss, sparsity_loss, total_loss,
                 learning_rate=None, grad_norm=None, n_active_dims_total=None):
        if self.local_rank != 0:
            return
        self.step_writer.writerow({
            "step": step,
            "epoch": f"{epoch:.4f}",
            "ce_loss": f"{ce_loss:.6f}",
            "sparsity_loss": f"{sparsity_loss:.6f}",
            "total_loss": f"{total_loss:.6f}",
            "learning_rate": f"{learning_rate:.2e}" if learning_rate else "",
            "grad_norm": f"{grad_norm:.4f}" if grad_norm else "",
            "n_active_dims_total": n_active_dims_total or "",
            "timestamp": time.strftime("%H:%M:%S"),
        })

    # ── mask 통계 로그 ────────────────────────────────────────────────────────
    def log_mask_stats(self, step, epoch, layer_idx, mask_np, threshold=0.0):
        if self.local_rank != 0:
            return
        import numpy as np
        active = (mask_np > threshold)
        self.mask_writer.writerow({
            "step": step,
            "epoch": f"{epoch:.4f}",
            "layer_idx": layer_idx,
            "mask_mean": f"{mask_np.mean():.6f}",
            "mask_max": f"{mask_np.max():.6f}",
            "mask_min": f"{mask_np.min():.6f}",
            "mask_std": f"{mask_np.std():.6f}",
            "n_active": int(active.sum()),
            "n_dead": int((~active).sum()),
            "pct_active": f"{active.mean() * 100:.2f}",
            "n_groups": len(mask_np),
        })

    # ── eval 로그 ─────────────────────────────────────────────────────────────
    def log_eval(self, epoch, step, eval_loss, eval_acc=None,
                 n_active_dims_total=None, n_active_per_layer=None):
        if self.local_rank != 0:
            return
        self.eval_writer.writerow({
            "epoch": f"{epoch:.4f}",
            "step": step,
            "eval_loss": f"{eval_loss:.6f}",
            "eval_acc": f"{eval_acc * 100:.4f}" if eval_acc is not None else "",
            "n_active_dims_total": n_active_dims_total or "",
            "n_active_per_layer": json.dumps(n_active_per_layer) if n_active_per_layer else "",
        })

    # ── mask 스냅샷 저장 ──────────────────────────────────────────────────────
    def save_epoch_masks(self, epoch, mask_dict, threshold=0.0):
        """mask_dict: {layer_idx(int): mask_values(list[float])}"""
        if self.local_rank != 0:
            return
        data = {}
        for layer_idx, vals in mask_dict.items():
            import numpy as np
            arr = [max(0.0, v) for v in vals]  # clamp
            n_active = sum(1 for v in arr if v > threshold)
            data[str(layer_idx)] = {
                "mask_values": arr,
                "n_active": n_active,
                "n_total": len(arr),
                "pct_active": n_active / len(arr) * 100,
                "mean": float(sum(arr) / len(arr)),
            }
        path = os.path.join(self.masks_dir, f"epoch_{epoch:.1f}.json")
        with open(path, "w") as f:
            json.dump({"epoch": epoch, "layers": data}, f, indent=2)

    def save_final_masks(self, mask_dict, threshold=0.0):
        if self.local_rank != 0:
            return
        self.save_epoch_masks(-1.0, mask_dict, threshold)
        # Also save to mask_final.json (separate, easy to find)
        data = {}
        for layer_idx, vals in mask_dict.items():
            arr = [max(0.0, v) for v in vals]
            keep_idx = [i for i, v in enumerate(arr) if v > threshold]
            data[str(layer_idx)] = {
                "mask_values": arr,
                "keep_indices": keep_idx,
                "n_keep": len(keep_idx),
                "n_total": len(arr),
                "pct_keep": len(keep_idx) / len(arr) * 100,
            }
        path = os.path.join(self.metrics_dir, "mask_final.json")
        with open(path, "w") as f:
            json.dump({"threshold": threshold, "layers": data}, f, indent=2)
        return path

    def close(self):
        if self.local_rank != 0:
            return
        for f in [self._step_f, self._mask_f, self._eval_f]:
            try:
                f.close()
            except Exception:
                pass
