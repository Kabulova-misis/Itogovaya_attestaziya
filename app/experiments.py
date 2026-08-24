"""Единый список конфигураций сетки — используется скриптами и ноутбуком."""

from __future__ import annotations

GRID = [
    {"name": "cnn_lr1e-3_do0.5", "architecture": "simple_cnn", "lr": 1e-3, "dropout": 0.5, "batch_size": 64},
    {"name": "cnn_lr1e-4_do0.5", "architecture": "simple_cnn", "lr": 1e-4, "dropout": 0.5, "batch_size": 64},
    {"name": "cnn_lr1e-3_do0.3", "architecture": "simple_cnn", "lr": 1e-3, "dropout": 0.3, "batch_size": 64},
    # тюнинг batch size на победителе по lr/dropout
    {"name": "cnn_lr1e-3_do0.3_bs32", "architecture": "simple_cnn", "lr": 1e-3, "dropout": 0.3, "batch_size": 32},
    {"name": "cnn_lr1e-3_do0.3_bs128", "architecture": "simple_cnn", "lr": 1e-3, "dropout": 0.3, "batch_size": 128},
    {"name": "resnet_lr1e-3_do0.5", "architecture": "resnet18", "lr": 1e-3, "dropout": 0.5, "batch_size": 64},
]

# Лимиты обучения: patience должен реально сработать (см. 07-ИСПРАВЛЕНИЯ C5).
EPOCHS = 45
PATIENCE = 4
QUICK_EPOCHS = 4
QUICK_PATIENCE = 2
