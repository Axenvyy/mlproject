import os
import json
import logging
import math
from typing import Dict, Optional
import collections

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
from torch import nn
from omegaconf import DictConfig, OmegaConf
from torch.nn.modules.batchnorm import _BatchNorm

from deepfense.training.base_trainer import BaseTrainer
from deepfense.utils.registry import register_trainer
from deepfense.training.evaluations.evaluator import Evaluator
from deepfense.utils.visualization import plot_metric_trend
from deepfense.training.optimizers.utils import SAM


@register_trainer("StandardTrainer")
class StandardTrainer(BaseTrainer):
    """
    Standard supervised trainer.
    """

    def __init__(
            self,
            model: nn.Module,
            train_loader,
            val_loader,
            config: DictConfig,
    ):
        """
        Args:
            model: The ModularDetector model.
            train_loader: Training dataloader.
            val_loader: Validation dataloader.
            config: The 'training' section of the config (DictConfig).
        """
        super().__init__(model, config)

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.ddp = config.get("_ddp", False)
        self.rank = config.get("_rank", 0)
        self.is_main = (self.rank == 0)

        self.results_dir = os.path.join(self.config.output_dir, "results")
        self.ckpts_dir = os.path.join(self.config.output_dir, "ckpts")
        self.plots_dir = os.path.join(self.config.output_dir, "plots")
        if self.is_main:
            os.makedirs(self.results_dir, exist_ok=True)
            os.makedirs(self.ckpts_dir, exist_ok=True)
            os.makedirs(self.plots_dir, exist_ok=True)

        # Optimizers / Schedulers
        self.use_sam = self.config.get("use_sam_optimization", False)
        self.optimizer = self._build_optimizer(config.optimizer)
        if self.use_sam:
            print("Using SAM optimization with base optimizer as {}".format(self.optimizer.__class__.__name__))
            self.optimizer = SAM(self._unwrapped_model().parameters(), self.optimizer, rho=config.get("rho_sam", 0.05),
                                 lr=config.get("lr", 1e-6),
                                 weight_decay=config.get("weight_decay", 1e-04),
                                 betas=config.get("betas", (0.9, 0.999)))
        self.scheduler = (
            self._build_scheduler(config.scheduler)
            if config.get("scheduler")
            else None
        )

        # Evaluator
        metrics_config = config.get("metrics", None)
        if metrics_config and hasattr(self._unwrapped_model(), "main_loss_type"):
            metrics_config["loss"] = self._unwrapped_model().main_loss_type

        self.evaluator = Evaluator(metrics_config) if metrics_config else None

        # History tracking
        # Structure: self.metric_history[metric_name][split_name] = [(epoch, val), ...]
        self.metric_history = collections.defaultdict(lambda: collections.defaultdict(list))

        # WandB
        if self.config.get("wandb", False):
            import wandb

            self.wandb = wandb
            wandb_config = OmegaConf.to_container(config, resolve=True)
            wandb.init(
                project=self.config.get("wandb_project", "DeepFense"),
                config=wandb_config
            )
        else:
            self.wandb = None

        self.logger = logging.getLogger("trainer")

        # Visualization Unit
        self.use_steps_for_viz = (self.config.get("eval_every_steps") is not None)
        self.viz_unit = "Step" if self.use_steps_for_viz else "Epoch"
        self.accum_steps = config.get("gradient_accumulation_steps", 1)
        if self.accum_steps < 1:
            raise ValueError("gradient_accumulation_steps must be at least 1.")

        self.checkpoint_every_steps = config.get("checkpoint_every_steps", 0) or 0
        if (
            isinstance(self.checkpoint_every_steps, bool)
            or not isinstance(self.checkpoint_every_steps, int)
            or self.checkpoint_every_steps < 0
        ):
            raise ValueError("checkpoint_every_steps must be a non-negative integer.")
        self.resume_batch_idx = 0
        self.latest_checkpoint_step = None

        # Early Stopping
        self.early_stopping_patience = config.get("early_stopping_patience", None)
        self.early_stopping_counter = 0
        self.best_metric_val = None  # Separate from self.best_metric which is tracked for saving best model

    def _unwrapped_model(self):
        """Return the raw detector, unwrapping DDP and _DDPForwardWrapper."""
        if self.ddp:
            return self.model.module.detector
        return self.model

    def train(self):
        self.model.train()

        num_params = sum(p.numel() for p in self._unwrapped_model().parameters() if p.requires_grad)
        if self.is_main:
            self.logger.info(f"Trainable parameters: {num_params:,}")
            if self.ddp:
                import torch.distributed as dist
                self.logger.info(f"Training with DDP on {dist.get_world_size()} GPUs")

        for epoch in range(self.start_epoch, self.config.epochs):
            current_epoch = epoch + 1

            sampler = getattr(self.train_loader, "sampler", None)
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            total_batches = len(self.train_loader)
            start_batch_idx = self.resume_batch_idx if epoch == self.start_epoch else 0
            self.resume_batch_idx = 0
            sampler_can_resume = sampler is not None and hasattr(
                sampler, "set_start_index"
            )
            if sampler_can_resume:
                sampler.set_start_index(
                    start_batch_idx * (self.train_loader.batch_size or 1)
                )

            loop = tqdm(
                self.train_loader, desc=f"Epoch {current_epoch}/{self.config.epochs}",
                disable=not self.is_main,
            )

            epoch_loss_sum = 0.0
            epoch_train_losses = []

            # Initialize gradients
            self.optimizer.zero_grad()

            for loader_batch_idx, batch in enumerate(loop):
                if not sampler_can_resume and loader_batch_idx < start_batch_idx:
                    continue

                batch_idx = (
                    loader_batch_idx
                    if sampler_can_resume
                    else loader_batch_idx - start_batch_idx
                )
                global_batch_idx = start_batch_idx + batch_idx
                previous_step = self.global_step
                loss = self._train_step(batch, global_batch_idx, epoch)
                optimizer_updated = self.global_step != previous_step

                epoch_loss_sum += loss
                epoch_train_losses.append(loss)

                if (
                        self.is_main
                        and self.config.get("batch_log_interval") is not None
                        and global_batch_idx != 0
                        and global_batch_idx % self.config.batch_log_interval == 0
                ):
                    lr = self._current_lr()
                    running_avg_loss = epoch_loss_sum / (batch_idx + 1)

                    self.logger.info(
                        f"[Epoch {current_epoch}] [Batch {global_batch_idx}] Running Avg Loss={running_avg_loss:.4f} LR={lr:.6f}"
                    )
                    if self.wandb:
                        self.wandb.log(
                            {
                                "train/running_avg_loss": running_avg_loss,
                                "lr": lr,
                                "step": self.global_step,
                            }
                        )

                    if self.use_steps_for_viz:
                        self.metric_history["loss"]["Train"].append((self.global_step, running_avg_loss))

                if (
                        self.is_main
                        and optimizer_updated
                        and self.config.get("eval_every_steps")
                        and self.global_step % self.config.eval_every_steps == 0
                ):
                    metrics = self.evaluate(
                        current_epoch, self.global_step, eval_reason="step"
                    )
                    batch_to_resume = (
                        global_batch_idx
                        if global_batch_idx + 1 < total_batches
                        else None
                    )
                    self._maybe_checkpoint(
                        metrics,
                        current_epoch,
                        self.global_step,
                        batch_idx=batch_to_resume,
                    )

                if (
                    self.is_main
                    and optimizer_updated
                    and self.checkpoint_every_steps
                    and self.global_step % self.checkpoint_every_steps == 0
                    and global_batch_idx + 1 < total_batches
                ):
                    self.save_checkpoint(
                        current_epoch,
                        self.global_step,
                        batch_idx=global_batch_idx,
                        latest=True,
                    )

                if self.config.get("max_steps") and self.global_step >= self.config.max_steps:
                    if self.is_main:
                        if (
                            self.checkpoint_every_steps
                            and self.latest_checkpoint_step != self.global_step
                        ):
                            batch_to_resume = (
                                global_batch_idx
                                if global_batch_idx + 1 < total_batches
                                else None
                            )
                            self.save_checkpoint(
                                current_epoch,
                                self.global_step,
                                batch_idx=batch_to_resume,
                                latest=True,
                            )
                        self.logger.info("Reached max steps; exiting.")
                    return

            if start_batch_idx >= total_batches:
                raise ValueError(
                    f"Checkpoint batch position {start_batch_idx} is outside "
                    f"the training epoch of {total_batches} batches."
                )

            avg_epoch_loss = np.mean(epoch_train_losses)
            if self.is_main:
                self.logger.info(f"--- Epoch {current_epoch} Summary ---")
                self.logger.info(f"Average Train Loss: {avg_epoch_loss:.4f}")

                if not self.use_steps_for_viz:
                    self.metric_history["loss"]["Train"].append((current_epoch, avg_epoch_loss))

                if self.wandb:
                    self.wandb.log(
                        {"train/epoch_loss": avg_epoch_loss, "epoch": current_epoch},
                        step=self.global_step,
                    )

            eval_interval = self.config.get("eval_every_epochs", 1)
            stop_training = False
            if current_epoch % eval_interval == 0 and self.is_main:
                metrics = self.evaluate(
                    current_epoch, self.global_step, eval_reason="epoch"
                )
                self._maybe_checkpoint(
                    metrics, current_epoch, self.global_step, batch_idx=None
                )

                if self.early_stopping_patience is not None:
                    stop_training = self._check_early_stopping(metrics)

            if self.ddp:
                import torch.distributed as dist
                stop_tensor = torch.tensor([1 if stop_training else 0], device=self.device)
                dist.broadcast(stop_tensor, src=0)
                stop_training = stop_tensor.item() == 1

            if stop_training:
                if self.checkpoint_every_steps:
                    self.save_checkpoint(
                        current_epoch,
                        self.global_step,
                        batch_idx=None,
                        latest=True,
                    )
                if self.is_main:
                    self.logger.info(
                        f"Early stopping triggered after {self.early_stopping_patience} epochs of no improvement.")
                break

            if self.scheduler and not isinstance(
                    self.scheduler, torch.optim.lr_scheduler.OneCycleLR
            ):
                self.scheduler.step()

            if self.checkpoint_every_steps:
                self.save_checkpoint(
                    current_epoch,
                    self.global_step,
                    batch_idx=None,
                    latest=True,
                )

    def _train_step(self, batch, batch_idx, epoch):
        x = batch["x"].to(self.device)
        labels = batch["label"].to(self.device)
        mask = batch.get("mask", None)

        # Handle 'concat' augmentation (x: [B, N_aug, T])
        if x.ndim == 3 and labels.shape[0] == x.shape[0]:
            B, N, T = x.shape
            x = x.view(B * N, T)
            labels = labels.repeat_interleave(N)

            if mask is not None:
                if mask.ndim == 3:
                    mask = mask.view(B * N, T)
                elif mask.ndim == 2:
                    mask = mask.repeat_interleave(N, dim=0)

        if mask is not None:
            mask = mask.to(self.device)

        if self.ddp:
            outputs = self.model(x, mask=mask, labels=labels)
            loss = outputs["loss"]
        else:
            outputs = self.model(x, mask) if mask is not None else self.model(x)
            loss = self.model.compute_loss(outputs, labels)

        loss = loss / self.accum_steps
        loss.backward()

        if (batch_idx + 1) % self.accum_steps == 0:
            if not self.use_sam:
                self.optimizer.step()
            else:
                if epoch < self.start_epoch + 2:
                    self.optimizer.base_optimizer.step()
                else:
                    self.optimizer.first_step(zero_grad=True)
                    self.disable_running_stats()
                    if self.ddp:
                        outputs = self.model(x, mask=mask, labels=labels)
                        loss = outputs["loss"]
                    else:
                        outputs = self.model(x, mask) if mask is not None else self.model(x)
                        loss = self.model.compute_loss(outputs, labels)
                    loss.backward()
                    self.optimizer.second_step(zero_grad=True)
            self.optimizer.zero_grad()
            self.global_step += 1

            if self.scheduler and isinstance(
                self.scheduler, torch.optim.lr_scheduler.OneCycleLR
            ):
                self.scheduler.step()

        return loss.item() * self.accum_steps

    def evaluate(self, epoch, step, eval_reason: str = None):
        self.model.eval()
        detector = self._unwrapped_model()
        all_labels, all_scores, all_names, all_losses = [], [], [], []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Evaluating", leave=False):
                x = batch["x"].to(self.device)
                labels = batch["label"].to(self.device)
                mask = batch.get("mask", None)
                if mask is not None:
                    mask = mask.to(self.device)
                names = batch["dataset_name"]

                outputs = (
                    detector(x, mask=mask) if mask is not None else detector(x)
                )
                scores = outputs["scores"]

                batch_loss = detector.compute_loss(outputs, labels)
                all_losses.append(batch_loss.detach().cpu().item())

                if torch.is_tensor(scores):
                    scores = scores.detach().cpu().numpy()
                if torch.is_tensor(labels):
                    labels = labels.detach().cpu().numpy()

                all_labels.append(labels)
                all_scores.append(scores)
                all_names.extend(names)

        labels = np.concatenate(all_labels, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        names = np.array(all_names)

        results = {}
        results["loss"] = float(np.mean(all_losses))

        average_metrics = self._compute_metrics(labels, scores)
        if isinstance(average_metrics, dict):
            results.update(average_metrics)
        else:
            results["average"] = average_metrics

        for ds in np.unique(names):
            mask_ds = names == ds
            results[str(ds)] = self._compute_metrics(labels[mask_ds], scores[mask_ds])

        # --- History Tracking & Trend Plotting ---
        # Use Step or Epoch as x-axis
        x_val = step if self.use_steps_for_viz else epoch
        self._update_history(x_val, results)
        self._plot_metric_trends(x_val)

        # Logging to Console & JSON
        self._log_results(epoch, step, eval_reason, results)

        if self.wandb:
            self._log_wandb(step, results)

        self.model.train()
        return results

    def _update_history(self, x_val, results):
        # 1. Val Loss
        if "loss" in results:
            self.metric_history["loss"]["Val"].append((x_val, results["loss"]))

        ignore_keys = ["loss", "average"]

        for key, val in results.items():
            if key in ignore_keys:
                continue

            # A. Top-level Scalar = Weighted Average across all datasets
            if isinstance(val, (int, float, np.number)):
                # Store under "Average" series for that metric
                # key is metric name (e.g. "EER")
                self.metric_history[key]["Average"].append((x_val, float(val)))

            # B. Nested Dict = Per-Dataset Metrics
            elif isinstance(val, dict):
                # key is Dataset Name (e.g. "ASVSpoof")
                dataset_name = key
                for metric_name, metric_val in val.items():
                    if isinstance(metric_val, (int, float, np.number)):
                        # Add this dataset's line to the metric's plot
                        self.metric_history[metric_name][dataset_name].append((x_val, float(metric_val)))

    def _plot_metric_trends(self, x_val):
        # Plot each metric history (Train vs Val comparison supported)
        for metric_name, history_dict in self.metric_history.items():
            if not history_dict:
                continue

            # Save locally
            save_path = os.path.join(self.plots_dir, f"trend_{metric_name}.png")

            # Use updated visualization util that supports dict {Split: history}
            plot_metric_trend(history_dict, metric_name, save_path, xlabel=self.viz_unit)

            # Log to WandB if enabled
            if self.wandb:
                self.wandb.log({f"plots/{metric_name}": self.wandb.Image(save_path)}, step=self.global_step)

    def _log_results(self, epoch, step, eval_reason, results):
        if eval_reason == "step":
            title = f"--- 🏃 Mid-Epoch Validation (Epoch {epoch}, Step {step}) ---"
        elif eval_reason == "epoch":
            title = f"--- 🏁 End-of-Epoch Validation (Epoch {epoch}) ---"
        else:
            title = f"--- Validation Results (Epoch {epoch}, Step {step}) ---"

        self.logger.info(title)

        top_level_metrics = {}
        per_dataset_metrics = {}

        for ds_name, metric_values in results.items():
            if isinstance(metric_values, dict):
                per_dataset_metrics[ds_name] = metric_values
            else:
                top_level_metrics[ds_name] = metric_values

        avg_metrics_str = ", ".join(
            [
                f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                for k, v in top_level_metrics.items()
            ]
        )
        self.logger.info(f"📈 Average Metrics: {avg_metrics_str}")

        for ds_name, metrics_dict in per_dataset_metrics.items():
            ds_metrics_str = ", ".join(
                [
                    f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                    for k, v in metrics_dict.items()
                ]
            )
            self.logger.info(f"📊 Dataset '{ds_name}': {ds_metrics_str}")
        self.logger.info("--------------------------------------------------")

        json_path = os.path.join(
            self.results_dir, f"metrics_epoch{epoch}_step{step}.json"
        )
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)

    def _log_wandb(self, step, results):
        top_level_metrics = {}
        per_dataset_metrics = {}
        for ds_name, metric_values in results.items():
            if isinstance(metric_values, dict):
                per_dataset_metrics[ds_name] = metric_values
            else:
                top_level_metrics[ds_name] = metric_values

        self.wandb.log(top_level_metrics, step=step)
        for ds_name, metrics_dict in per_dataset_metrics.items():
            self.wandb.log(
                {f"{ds_name}/{k}": v for k, v in metrics_dict.items()}, step=step
            )

    def _compute_metrics(self, labels, scores):
        if self.evaluator:
            results = self.evaluator.evaluate(labels, scores)
        else:
            results = {}
        return results

    def _maybe_checkpoint(
        self, metrics: Dict, epoch: int, step: int, batch_idx=None
    ):
        metric = metrics
        monitor_metric = self.config.get("monitor_metric", "loss")
        monitor_mode = self.config.get("monitor_mode", "min")

        try:
            current_metric = metric
            for key in monitor_metric.split("."):
                current_metric = current_metric[key]
        except (KeyError, TypeError):
            self.logger.error(
                f"Could not find monitor_metric '{monitor_metric}' in metrics dict."
            )
            return

        better = (
            (current_metric > self.best_metric)
            if monitor_mode == "max"
            else (current_metric < self.best_metric)
        )
        if better:
            self.best_metric = current_metric
            self.save_checkpoint(
                epoch,
                step,
                is_best=True,
                batch_idx=batch_idx,
            )

    def _check_early_stopping(self, metrics: Dict):
        """
        Checks if training should stop based on early_stopping_patience.
        Updates self.early_stopping_counter.
        Returns True if should stop.
        """
        metric = metrics
        monitor_metric = self.config.get("monitor_metric", "loss")
        monitor_mode = self.config.get("monitor_mode", "min")

        try:
            current_metric = metric
            for key in monitor_metric.split("."):
                current_metric = current_metric[key]
        except (KeyError, TypeError):
            # If metric not found, don't stop, but log warning
            return False

        # Init best_metric_val if first time
        if self.best_metric_val is None:
            self.best_metric_val = current_metric
            return False

        better = (
            (current_metric > self.best_metric_val)
            if monitor_mode == "max"
            else (current_metric < self.best_metric_val)
        )

        if better:
            self.best_metric_val = current_metric
            self.early_stopping_counter = 0
        else:
            self.early_stopping_counter += 1
            self.logger.info(f"Early stopping counter: {self.early_stopping_counter}/{self.early_stopping_patience}")

        if self.early_stopping_counter >= self.early_stopping_patience:
            return True

        return False

    def _current_lr(self):
        opt = self.optimizer
        return opt.param_groups[0]["lr"]

    def save_checkpoint(
        self, epoch, step, is_best=False, batch_idx=None, latest=False
    ):
        if not self.is_main:
            return None

        state = {
            "model_state": self._unwrapped_model().state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "epoch": epoch,
            "step": step,
            "batch_idx": batch_idx,
            "best_metric": self.best_metric,
            "score_version": self._score_version(),
        }

        if latest:
            fname = os.path.join(self.ckpts_dir, "latest.pth")
            temporary_path = f"{fname}.tmp"
            torch.save(state, temporary_path)
            os.replace(temporary_path, fname)
            self.latest_checkpoint_step = step
            self.logger.info(
                f"Saved rolling checkpoint: {fname} "
                f"(epoch {epoch}, step {step}, batch {batch_idx})"
            )
        else:
            prefix = f"ckpt_epoch{epoch:03d}_step{step:06d}"
            fname = os.path.join(self.ckpts_dir, f"{prefix}.pth")
            torch.save(state, fname)
            self.logger.info(f"Saved checkpoint: {fname}")

        if is_best:
            best_path = os.path.join(self.config.output_dir, "best_model.pth")
            torch.save(state, best_path)
            self.logger.info(f"Saved BEST checkpoint: {best_path}")

        return fname

    def _score_version(self):
        model = self._unwrapped_model()
        if getattr(model, "main_loss_type", None) == "CrossEntropy":
            loss = model.losses[model.main_loss_idx]
            if loss.num_classes == 2:
                return "cross_entropy_logit_difference_v1"
        return None

    def load_checkpoint(self, path, load_optimizer=True, learning_rate=None):
        if learning_rate is not None:
            if not math.isfinite(learning_rate) or learning_rate <= 0:
                raise ValueError("Resume learning rate must be finite and positive.")
            if self.scheduler is not None:
                raise ValueError(
                    "Overriding the resume learning rate is not supported with a scheduler."
                )
        state = torch.load(path, map_location=self.device)
        self._unwrapped_model().load_state_dict(state["model_state"])
        if load_optimizer:
            opt_state = state.get("optimizer_state", None)
            if opt_state:
                self.optimizer.load_state_dict(opt_state)
        scheduler_state = state.get("scheduler_state")
        if self.scheduler is not None and scheduler_state:
            self.scheduler.load_state_dict(scheduler_state)
        if learning_rate is not None:
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate
            self.logger.info(f"Overrode resumed optimizer learning rate: {learning_rate}")

        saved_epoch = state.get("epoch", 0)
        saved_batch_idx = state.get("batch_idx")
        if saved_batch_idx is None:
            self.start_epoch = saved_epoch
            self.resume_batch_idx = 0
        else:
            if saved_epoch < 1 or saved_batch_idx < 0:
                raise ValueError(
                    "Checkpoint contains an invalid epoch or batch position."
                )
            self.start_epoch = saved_epoch - 1
            self.resume_batch_idx = saved_batch_idx + 1
        self.global_step = state.get("step", 0)
        score_version = self._score_version()
        if (
            score_version is not None
            and state.get("score_version") != score_version
            and self.config.get("monitor_metric", "loss") != "loss"
        ):
            self.best_metric = (
                -math.inf if self.config.get("monitor_mode", "min") == "max"
                else math.inf
            )
            self.logger.warning(
                "Checkpoint best metric used legacy CrossEntropy scores; "
                "resetting it because corrected scores are not comparable."
            )
        else:
            self.best_metric = state.get("best_metric", self.best_metric)
        self.latest_checkpoint_step = self.global_step
        if self.checkpoint_every_steps and self.is_main:
            self.save_checkpoint(
                saved_epoch,
                self.global_step,
                batch_idx=saved_batch_idx,
                latest=True,
            )
        if self.is_main:
            self.logger.info(f"Loaded checkpoint from {path}")

    def infer(self, x):
        self.model.eval()
        return self.model(images)

    def disable_running_stats(self):
        def _disable(module):
            if isinstance(module, _BatchNorm):
                module.backup_momentum = module.momentum
                module.momentum = 0

        self.model.apply(_disable)
