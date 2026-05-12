from __future__ import annotations

import torch
import torch.nn as nn
from typing import Callable, List


class ZeroOrderOptimizer:
    """
    SPSA (Simultaneous Perturbation Stochastic Approximation) с momentum.
    Использует 2 вызова loss_fn на шаг.
    """
    def __init__(self, model: nn.Module, lr: float = 0.01, eps: float = 0.001, momentum: float = 0.9):
        self.model = model
        self.lr = lr
        self.eps = eps
        self.momentum = momentum

        # По умолчанию настраиваем только финальную голову
        self.layer_names: List[str] = ["fc.weight", "fc.bias"]

        # Словарь для momentum
        self._velocities = {}

    def _active_params(self) -> dict[str, nn.Parameter]:
        named = dict(self.model.named_parameters())
        missing = [n for n in self.layer_names if n not in named]
        if missing:
            raise KeyError(f"Layers not found: {missing}")
        return {n: named[n] for n in self.layer_names}

    def step(self, loss_fn: Callable[[], float]) -> float:
        params = self._active_params()

        with torch.no_grad():
            # 1) Сохраняем исходные веса
            original = {n: p.data.clone() for n, p in params.items()}

            # 2) Вычисляем f(x) без возмущения
            loss_before = loss_fn()

            # 3) Генерируем один общий вектор возмущений Δ (Bernoulli ±1)
            deltas = {}
            for n, p in params.items():
                deltas[n] = torch.randint(0, 2, p.shape, device=p.device, dtype=p.dtype) * 2 - 1

            # 4) f(x + eps * Δ)
            for n, p in params.items():
                p.data = original[n] + self.eps * deltas[n]
            loss_plus = loss_fn()

            # 5) Восстанавливаем исходные веса
            for n, p in params.items():
                p.data = original[n]

            # 6) Оценка градиента (одноточечная формула SPSA)
            g_factor = (loss_plus - loss_before) / self.eps

            # 7) Обновление с momentum
            for n, p in params.items():
                grad_estimate = g_factor * deltas[n]
                if n not in self._velocities:
                    self._velocities[n] = torch.zeros_like(p.data)
                self._velocities[n] = self.momentum * self._velocities[n] + grad_estimate
                p.data -= self.lr * self._velocities[n]

        return loss_before