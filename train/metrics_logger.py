"""
TrimLLM Metrics Logger
Tracks:
  1. step_metrics.csv     - step loss, grad_norm, learning_rate, events
  2. layer_scan.csv       - per-layer acc when temporarily dropped + baseline + drop_cost
  3. drop_events.csv      - drop decision with scan variance, pre-drop acc, drop costs
  4. eval_metrics.csv     - eval loss/acc per epoch
  5. activation_norm_traj.csv - per-layer activation norms at each drop_iter
  6. layer_grad_norm.csv  - per-layer gradient norms (sampled every N steps)
  7. weight_norm_traj.csv - per-layer weight Frobenius norms at each drop_iter
Writes to {output_dir}/trimllm_metrics/
"""
import csv
import os
import time


class TrimLLMMetricsLogger:
    def __init__(self, output_dir, task_name, local_rank=0):
        self.local_rank = local_rank
        self.task_name = task_name
        if self.local_rank != 0:
            return

        self.metrics_dir = os.path.join(output_dir, "trimllm_metrics")
        os.makedirs(self.metrics_dir, exist_ok=True)

        # 1. Step-level: loss + grad_norm + lr + events
        self._step_f, self.step_writer = self._open_csv(
            "step_metrics.csv",
            ["step", "epoch", "loss", "grad_norm", "learning_rate", "event", "note", "timestamp"],
        )

        # 2. Layer scan: per-layer acc when temporarily dropped, with baseline
        self._scan_f, self.scan_writer = self._open_csv(
            "layer_scan.csv",
            ["drop_iter", "epoch", "layer_idx", "type",
             "acc_when_dropped", "acc_baseline", "drop_cost"],
        )

        # 3. Drop events: which layer was dropped, with scan variance + drop costs
        self._drop_f, self.drop_writer = self._open_csv(
            "drop_events.csv",
            [
                "drop_iter", "epoch", "step",
                "drop_type", "dropped_layer_idx", "drop_acc",
                "pre_drop_eval_acc",
                "scan_attn_variance", "scan_ffn_variance",
                "attn_max_drop_cost", "ffn_max_drop_cost",
                "total_attn_removed", "total_ffn_removed",
                "attn_removed_list", "ffn_removed_list",
            ],
        )

        # 4. Eval per epoch
        self._eval_f, self.eval_writer = self._open_csv(
            "eval_metrics.csv",
            ["epoch", "step", "eval_loss", "eval_acc", "drop_iter", "n_layers_remaining"],
        )

        # 5. Activation norm trajectory: per-layer activation stats at each drop_iter
        self._act_f, self.act_writer = self._open_csv(
            "activation_norm_traj.csv",
            ["drop_iter", "epoch", "layer_idx", "component",
             "fro_norm", "l1_norm", "l2_norm", "mean", "std", "kurtosis", "is_removed"],
        )

        # 6. Per-layer gradient norms (sampled every N steps)
        self._grad_f, self.grad_writer = self._open_csv(
            "layer_grad_norm.csv",
            ["step", "epoch", "layer_idx", "component", "grad_norm"],
        )

        # 7. Weight norm trajectory: per-layer weight Frobenius norms at each drop_iter
        self._wnorm_f, self.wnorm_writer = self._open_csv(
            "weight_norm_traj.csv",
            ["drop_iter", "epoch", "layer_idx", "component", "weight_fro_norm"],
        )

        # 8. Remaining-layer snapshot: per-epoch state of each layer (active/attn_dropped/ffn_dropped/both_dropped)
        self._remain_f, self.remain_writer = self._open_csv(
            "remaining_layers.csv",
            ["drop_iter", "epoch", "layer_idx",
             "attn_active", "ffn_active", "status",
             "eval_loss", "eval_acc"],
        )

        self._last_drop_step = None
        self._last_loss = None
        self._step_count = 0
        self._FLUSH_EVERY = 100  # step_metrics: 100 step마다 flush

    def _open_csv(self, filename, headers):
        path = os.path.join(self.metrics_dir, filename)
        f = open(path, "w", newline="", buffering=65536)  # 64KB buffer (NFS 최적화)
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        f.flush()
        return f, writer

    def _ts(self):
        return time.strftime("%H:%M:%S")

    def _fmt(self, v, digits=6):
        return round(v, digits) if v is not None else ""

    # ------------------------------------------------------------------ #
    # 1. Step metrics
    # ------------------------------------------------------------------ #
    def log_step(self, step, epoch, loss, grad_norm=None, learning_rate=None,
                 event=None, note=None):
        if self.local_rank != 0:
            return
        self._last_loss = loss
        self.step_writer.writerow({
            "step": step,
            "epoch": round(epoch, 4),
            "loss": self._fmt(loss),
            "grad_norm": self._fmt(grad_norm),
            "learning_rate": self._fmt(learning_rate, 8) if learning_rate is not None else "",
            "event": event or "",
            "note": note or "",
            "timestamp": self._ts(),
        })
        self._step_count += 1
        if self._step_count % self._FLUSH_EVERY == 0:
            self._step_f.flush()

    # ------------------------------------------------------------------ #
    # 2. Layer scan
    # ------------------------------------------------------------------ #
    def log_layer_scan(self, drop_iter, epoch, layer_idx, layer_type, acc,
                       acc_baseline=None):
        """layer_type: 'attn' or 'ffn'"""
        if self.local_rank != 0:
            return
        drop_cost = None
        if acc_baseline is not None and acc is not None:
            drop_cost = acc_baseline - acc  # positive = this layer was important
        self.scan_writer.writerow({
            "drop_iter": drop_iter,
            "epoch": round(epoch, 4),
            "layer_idx": layer_idx,
            "type": layer_type,
            "acc_when_dropped": self._fmt(acc),
            "acc_baseline": self._fmt(acc_baseline),
            "drop_cost": self._fmt(drop_cost),
        })

    # ------------------------------------------------------------------ #
    # 3. Drop event
    # ------------------------------------------------------------------ #
    def log_drop_event(
        self, drop_iter, epoch, step,
        drop_type, dropped_layer_idx, drop_acc,
        total_attn_removed, total_ffn_removed,
        attn_removed_list, ffn_removed_list,
        pre_drop_eval_acc=None,
        scan_attn_variance=None, scan_ffn_variance=None,
        attn_max_drop_cost=None, ffn_max_drop_cost=None,
    ):
        if self.local_rank != 0:
            return
        self._last_drop_step = step
        self.drop_writer.writerow({
            "drop_iter": drop_iter,
            "epoch": round(epoch, 4),
            "step": step,
            "drop_type": drop_type,
            "dropped_layer_idx": dropped_layer_idx,
            "drop_acc": self._fmt(drop_acc),
            "pre_drop_eval_acc": self._fmt(pre_drop_eval_acc),
            "scan_attn_variance": self._fmt(scan_attn_variance),
            "scan_ffn_variance": self._fmt(scan_ffn_variance),
            "attn_max_drop_cost": self._fmt(attn_max_drop_cost),
            "ffn_max_drop_cost": self._fmt(ffn_max_drop_cost),
            "total_attn_removed": total_attn_removed,
            "total_ffn_removed": total_ffn_removed,
            "attn_removed_list": str(attn_removed_list),
            "ffn_removed_list": str(ffn_removed_list),
        })
        # Also mark in step_metrics
        self.log_step(
            step=step, epoch=epoch, loss=self._last_loss,
            event=f"DROP_{drop_type.upper()}_LAYER_{dropped_layer_idx}",
            note=f"acc={f'{drop_acc:.4f}' if drop_acc is not None else 'N/A'} cost={attn_max_drop_cost or ffn_max_drop_cost} "
                 f"attn={attn_removed_list} ffn={ffn_removed_list}",
        )
        # drop 이벤트는 중요하므로 즉시 flush
        for f in [self._step_f, self._drop_f]:
            f.flush()

    # ------------------------------------------------------------------ #
    # 4. Eval per epoch
    # ------------------------------------------------------------------ #
    def log_eval(self, epoch, step, eval_loss, eval_acc, drop_iter, n_layers_remaining):
        if self.local_rank != 0:
            return
        self.eval_writer.writerow({
            "epoch": round(epoch, 4),
            "step": step,
            "eval_loss": self._fmt(eval_loss),
            "eval_acc": self._fmt(eval_acc),
            "drop_iter": drop_iter,
            "n_layers_remaining": n_layers_remaining,
        })
        # epoch 경계마다 모든 파일 flush
        for f in [self._step_f, self._eval_f, self._scan_f, self._remain_f]:
            f.flush()

    # ------------------------------------------------------------------ #
    # 5. Activation norm trajectory
    # ------------------------------------------------------------------ #
    def log_activation_norm_traj(self, drop_iter, epoch, layer_names,
                                  fro_norms, l1_norms, l2_norms,
                                  means, stds, kurtoses,
                                  removed_names=None):
        """
        layer_names : list of strings like ['0 attn', '0 mlp', '1 attn', ...]
        All *_norms lists are parallel to layer_names; -1 means removed layer.
        removed_names : set of layer name strings that are permanently dropped.
        """
        if self.local_rank != 0:
            return
        if removed_names is None:
            removed_names = set()
        for idx, name in enumerate(layer_names):
            parts = name.split()
            layer_idx = parts[0] if parts else str(idx)
            component = parts[1] if len(parts) > 1 else "?"
            is_removed = name in removed_names
            self.act_writer.writerow({
                "drop_iter": drop_iter,
                "epoch": round(epoch, 4),
                "layer_idx": layer_idx,
                "component": component,
                "fro_norm": self._fmt(fro_norms[idx]) if not is_removed else "",
                "l1_norm": self._fmt(l1_norms[idx]) if not is_removed else "",
                "l2_norm": self._fmt(l2_norms[idx]) if not is_removed else "",
                "mean": self._fmt(float(means[idx])) if not is_removed else "",
                "std": self._fmt(float(stds[idx])) if not is_removed else "",
                "kurtosis": self._fmt(float(kurtoses[idx])) if not is_removed else "",
                "is_removed": 1 if is_removed else 0,
            })

    # ------------------------------------------------------------------ #
    # 6. Per-layer gradient norms
    # ------------------------------------------------------------------ #
    def log_layer_grad_norm(self, step, epoch, layer_idx, component, grad_norm):
        if self.local_rank != 0:
            return
        self.grad_writer.writerow({
            "step": step,
            "epoch": round(epoch, 4),
            "layer_idx": layer_idx,
            "component": component,
            "grad_norm": self._fmt(grad_norm),
        })

    # ------------------------------------------------------------------ #
    # 7. Weight norm trajectory
    # ------------------------------------------------------------------ #
    def log_weight_norm(self, drop_iter, epoch, layer_idx, component, weight_fro_norm):
        if self.local_rank != 0:
            return
        self.wnorm_writer.writerow({
            "drop_iter": drop_iter,
            "epoch": round(epoch, 4),
            "layer_idx": layer_idx,
            "component": component,
            "weight_fro_norm": self._fmt(weight_fro_norm),
        })

    # ------------------------------------------------------------------ #
    # 8. Remaining-layer snapshot
    # ------------------------------------------------------------------ #
    def log_remaining_layers(self, drop_iter, epoch, total_layer_count,
                              attn_removed, ffn_removed,
                              eval_loss=None, eval_acc=None):
        """
        Record the active/dropped status of every layer after each eval.
        status: 'active' | 'attn_dropped' | 'ffn_dropped' | 'both_dropped'
        No extra computation — uses lists already maintained by the trainer.
        """
        if self.local_rank != 0:
            return
        attn_set = set(attn_removed)
        ffn_set  = set(ffn_removed)
        for i in range(total_layer_count):
            a_dropped = i in attn_set
            f_dropped = i in ffn_set
            if a_dropped and f_dropped:
                status = "both_dropped"
            elif a_dropped:
                status = "attn_dropped"
            elif f_dropped:
                status = "ffn_dropped"
            else:
                status = "active"
            self.remain_writer.writerow({
                "drop_iter":   drop_iter,
                "epoch":       round(epoch, 4),
                "layer_idx":   i,
                "attn_active": 0 if a_dropped else 1,
                "ffn_active":  0 if f_dropped else 1,
                "status":      status,
                "eval_loss":   self._fmt(eval_loss),
                "eval_acc":    self._fmt(eval_acc),
            })

    def close(self):
        if self.local_rank != 0:
            return
        for f in [self._step_f, self._scan_f, self._drop_f, self._eval_f,
                  self._act_f, self._grad_f, self._wnorm_f, self._remain_f]:
            try:
                f.flush()
                f.close()
            except Exception:
                pass
