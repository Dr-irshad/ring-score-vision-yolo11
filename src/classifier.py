"""Stage 4 — ST-GCN and two-layer LSTM sequence classifiers.

Layer names match the research checkpoints (`st_gcn1` / `st_gcn2` / `st_gcn3`,
`spatial_conv`, `temporal_conv`, buffer `A`) so a trained state dict loads
without renaming. Omit the checkpoint path to build a randomly initialized network.

ST-GCN consumes ``(N, C, T, 17)`` and returns logits ``(N, num_classes)``.
The 7-channel network uses ``C = 7``. The legacy network uses ``C = 3``.
The LSTM consumes ``(N, T, F)`` with ``F = 16`` in the research baseline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

STGCN_LABELS: tuple[str, ...] = (
    "Bob_and_Weave",
    "Clinch_Hold",
    "Cross",
    "Guard_Block",
    "Jab",
    "Lead_Hook",
    "Lead_Uppercut",
    "Neutral_Movement",
    "Rear_Hook",
    "Rear_Uppercut",
)

LSTM_LABELS: tuple[str, ...] = ("Jab", "Cross", "Hook", "Uppercut")


class SkeletonGraph:
    """COCO-17 skeleton with a symmetrically normalized adjacency of shape ``(17, 17)``."""

    def __init__(self) -> None:
        self.num_nodes = 17
        self.edges = (
            (0, 1),
            (0, 2),
            (1, 3),
            (2, 4),
            (5, 6),
            (5, 7),
            (7, 9),
            (6, 8),
            (8, 10),
            (5, 11),
            (6, 12),
            (11, 12),
            (11, 13),
            (13, 15),
            (12, 14),
            (14, 16),
        )

    def adjacency(self) -> torch.Tensor:
        """Return the symmetrically normalized adjacency, shape ``(17, 17)``."""
        matrix = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        for start, end in self.edges:
            matrix[start, end] = 1.0
            matrix[end, start] = 1.0
        np.fill_diagonal(matrix, 1.0)
        row_sum = matrix.sum(axis=1)
        inverse_sqrt = np.zeros_like(row_sum)
        nonzero = row_sum > 0
        inverse_sqrt[nonzero] = np.power(row_sum[nonzero], -0.5)
        degree = np.diag(inverse_sqrt)
        normalized = degree @ matrix @ degree
        return torch.tensor(normalized, dtype=torch.float32)


class SpatialTemporalGraphConv(nn.Module):
    """Graph convolution over joints, then a temporal convolution.

    Input shape is ``(N, C_in, T, V)`` with ``V = 17``. Output shape is
    ``(N, C_out, T, V)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        adjacency: torch.Tensor,
        kernel_size: int = 9,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.register_buffer("A", adjacency)
        self.spatial_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.temporal_conv = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            padding=((kernel_size - 1) // 2, 0),
        )
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(out_channels)
        self.drop = nn.Dropout(dropout)
        if in_channels == out_channels:
            self.shortcut: nn.Module = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Apply one spatial-temporal graph block.

        Parameters
        ----------
        features :
            Shape ``(N, C_in, T, V)`` with ``V = 17``.

        Returns
        -------
        torch.Tensor
            Shape ``(N, C_out, T, V)``.
        """
        residual = self.shortcut(features)
        hidden = self.spatial_conv(features)
        hidden = torch.einsum("nctv,vw->nctw", hidden, self.A)
        hidden = self.temporal_conv(hidden)
        hidden = self.bn(hidden)
        return self.drop(self.relu(hidden + residual))


class STGCNClassifier(nn.Module):
    """Legacy 3-channel network on normalized (x, y, confidence).

    Forward input is ``(N, 3, T, 17)``. Forward output is ``(N, num_classes)``.
    """

    def __init__(self, adjacency: torch.Tensor, num_classes: int = 10) -> None:
        super().__init__()
        self.in_channels = 3
        self.st_gcn1 = SpatialTemporalGraphConv(3, 64, adjacency, dropout=0.3)
        self.st_gcn2 = SpatialTemporalGraphConv(64, 128, adjacency, dropout=0.4)
        self.st_gcn3 = SpatialTemporalGraphConv(128, 256, adjacency, dropout=0.4)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Classify a batch of 3-channel skeleton windows.

        Parameters
        ----------
        features :
            Shape ``(N, 3, T, 17)``.

        Returns
        -------
        torch.Tensor
            Class logits, shape ``(N, num_classes)``.
        """
        hidden = self.st_gcn1(features)
        hidden = self.st_gcn2(hidden)
        hidden = self.st_gcn3(hidden)
        hidden = self.global_pool(hidden).flatten(1)
        return self.fc(hidden)


class STGCNClassifier7(nn.Module):
    """7-channel network on hip-centered combat features.

    Forward input is ``(N, 7, T, 17)``. Forward output is ``(N, num_classes)``.
    """

    def __init__(self, adjacency: torch.Tensor, num_classes: int = 10) -> None:
        super().__init__()
        self.in_channels = 7
        self.st_gcn1 = SpatialTemporalGraphConv(7, 64, adjacency, kernel_size=5, dropout=0.25)
        self.st_gcn2 = SpatialTemporalGraphConv(64, 128, adjacency, kernel_size=5, dropout=0.3)
        self.st_gcn3 = SpatialTemporalGraphConv(128, 256, adjacency, kernel_size=5, dropout=0.35)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Classify a batch of 7-channel skeleton windows.

        Parameters
        ----------
        features :
            Shape ``(N, 7, T, 17)``.

        Returns
        -------
        torch.Tensor
            Class logits, shape ``(N, num_classes)``.
        """
        hidden = self.st_gcn1(features)
        hidden = self.st_gcn2(hidden)
        hidden = self.st_gcn3(hidden)
        hidden = self.global_pool(hidden).flatten(1)
        return self.fc(hidden)


class LSTMClassifier(nn.Module):
    """Two-layer LSTM over a per-frame kinematic vector.

    Forward input is ``(N, T, F)``. The research baseline uses ``F = 16``.
    Forward output is ``(N, num_classes)``.
    """

    def __init__(
        self,
        input_size: int = 16,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Classify a batch of kinematic sequences.

        Parameters
        ----------
        features :
            Shape ``(N, T, F)``. The research baseline uses ``F = 16``.

        Returns
        -------
        torch.Tensor
            Class logits, shape ``(N, num_classes)``. The recurrent state is zeros.
        """
        batch = features.size(0)
        h0 = features.new_zeros(self.num_layers, batch, self.hidden_size)
        c0 = features.new_zeros(self.num_layers, batch, self.hidden_size)
        output, _ = self.lstm(features, (h0, c0))
        return self.fc(output[:, -1, :])


def _unwrap_state_dict(payload: object) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict"):
            nested = payload.get(key)
            if isinstance(nested, dict):
                payload = nested
                break
    if not isinstance(payload, dict):
        raise TypeError("Checkpoint does not contain a state dict.")
    state = {str(key): value for key, value in payload.items() if torch.is_tensor(value)}
    if not state:
        raise TypeError("Checkpoint state dict is empty.")
    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return state


def _load_checkpoint(weights: str, device: torch.device) -> dict[str, torch.Tensor]:
    path = Path(weights)
    if not path.is_file():
        raise FileNotFoundError(f"Classifier weights not found: {weights}")
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location=device)
    except Exception:
        payload = torch.load(path, map_location=device, weights_only=False)
    return _unwrap_state_dict(payload)


def _stgcn_in_channels(state: dict[str, torch.Tensor]) -> int:
    for key, tensor in state.items():
        if key.endswith("st_gcn1.spatial_conv.weight"):
            return int(tensor.shape[1])
    raise KeyError("Could not read ST-GCN input channels from the checkpoint.")


def _final_linear_classes(state: dict[str, torch.Tensor], prefix: str) -> int | None:
    """Read the output width of the last linear layer under ``prefix``."""
    best_index = -1
    classes: int | None = None
    for key, tensor in state.items():
        if not key.startswith(prefix) or not key.endswith(".weight") or tensor.ndim != 2:
            continue
        head = key[len(prefix) :].split(".", 1)[0]
        if not head.isdigit():
            continue
        index = int(head)
        if index >= best_index:
            best_index = index
            classes = int(tensor.shape[0])
    return classes


class SequenceClassifier:
    """Run an ST-GCN or LSTM head. Without ``weights`` the network is randomly initialized."""

    def __init__(
        self,
        kind: str = "stgcn",
        weights: str | None = None,
        device: str | None = None,
    ) -> None:
        if kind not in {"stgcn", "lstm"}:
            raise ValueError("kind must be 'stgcn' or 'lstm'")
        self.kind = kind
        self.weights = weights.strip() if isinstance(weights, str) and weights.strip() else None
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.labels: tuple[str, ...] = ()
        self.in_channels = 7 if kind == "stgcn" else 16
        self.model: nn.Module
        self.initialized_randomly = self.weights is None
        self._build()

    def _build(self) -> None:
        state: dict[str, torch.Tensor] | None = None
        if self.weights:
            state = _load_checkpoint(self.weights, self.device)

        if self.kind == "stgcn":
            in_channels = _stgcn_in_channels(state) if state else 7
            num_classes = len(STGCN_LABELS)
            if state:
                detected = _final_linear_classes(state, "fc.")
                if detected is not None:
                    num_classes = detected
            adjacency = SkeletonGraph().adjacency()
            if in_channels == 7:
                model: nn.Module = STGCNClassifier7(adjacency, num_classes=num_classes)
            elif in_channels == 3:
                model = STGCNClassifier(adjacency, num_classes=num_classes)
            else:
                raise ValueError(f"Unsupported ST-GCN input channels: {in_channels}")
            self.in_channels = in_channels
            self.labels = STGCN_LABELS if num_classes == len(STGCN_LABELS) else tuple(
                f"class_{index}" for index in range(num_classes)
            )
            if state:
                model.load_state_dict(state)
        else:
            num_classes = len(LSTM_LABELS)
            input_size = 16
            hidden_size = 128
            num_layers = 2
            if state:
                if "fc.weight" in state:
                    num_classes = int(state["fc.weight"].shape[0])
                    hidden_size = int(state["fc.weight"].shape[1])
                if "lstm.weight_ih_l0" in state:
                    input_size = int(state["lstm.weight_ih_l0"].shape[1])
                layer_ids = {
                    int(key.split("weight_ih_l", 1)[1].split("_", 1)[0])
                    for key in state
                    if "weight_ih_l" in key and key.split("weight_ih_l", 1)[1][:1].isdigit()
                }
                if layer_ids:
                    num_layers = max(layer_ids) + 1
            model = LSTMClassifier(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                num_classes=num_classes,
            )
            self.in_channels = input_size
            self.labels = LSTM_LABELS if num_classes == len(LSTM_LABELS) else tuple(
                f"class_{index}" for index in range(num_classes)
            )
            if state:
                model.load_state_dict(state)

        self.model = model.to(self.device).eval()

    def predict(self, features: np.ndarray) -> tuple[str, float]:
        """Classify one window.

        Parameters
        ----------
        features :
            ST-GCN: ``(C, T, 17)`` with ``C`` equal to 7 or 3.
            LSTM: ``(T, F)`` with ``F`` equal to the checkpoint input size
            (16 in the research baseline).

        Returns
        -------
        tuple[str, float]
            Predicted label and softmax confidence.
        """
        array = np.asarray(features, dtype=np.float32)
        tensor = torch.tensor(array.tolist(), dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits.float(), dim=1)
            confidence, index = torch.max(probabilities, dim=1)
        class_index = int(index.item())
        label = self.labels[class_index] if 0 <= class_index < len(self.labels) else f"class_{class_index}"
        return label, float(confidence.item())
