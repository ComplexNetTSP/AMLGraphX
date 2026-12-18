"""Train a JODIE-style or TGN-style account-event model on IBM HI-Small."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import Tensor, nn
from torch_geometric.data import TemporalData

from amlgraphx.datasets import load_dataset
from amlgraphx.graph import GraphFeatureSpec, prepare_pyg_graph
from amlgraphx.sampling import causal_event_stream_loader

if __package__:
    from .ibm_data import temporal_sample
else:
    from ibm_data import temporal_sample


class _AccountMemoryModel(nn.Module):
    """Shared timestamp handling and state updates for the two example models."""

    def __init__(self, num_accounts: int, dimension: int) -> None:
        super().__init__()
        self.register_buffer("memory", torch.zeros(num_accounts, dimension))
        self.register_buffer("last_time", torch.zeros(num_accounts, dtype=torch.long))

    def _candidate_memory(
        self, src: Tensor, dst: Tensor, message: Tensor
    ) -> tuple[Tensor, Tensor]:
        raise NotImplementedError

    def _elapsed_hours(self, batch: TemporalData) -> Tensor:
        """Subtract integer nanoseconds before converting the small delta."""
        elapsed_ns = batch.t - self.last_time[batch.src]
        return (elapsed_ns.to(dtype=torch.float32) / 3.6e12).clamp(0, 24)

    def update_state(self, batch: TemporalData) -> None:
        """Apply memory updates after scoring each timestamp group."""
        with torch.no_grad():
            for timestamp in torch.unique_consecutive(batch.t):
                selected = batch.t == timestamp
                source, destination = self._candidate_memory(
                    batch.src[selected], batch.dst[selected], batch.msg[selected]
                )
                endpoint_ids = torch.cat((batch.src[selected], batch.dst[selected]))
                endpoint_states = torch.cat((source, destination))
                account_ids, inverse = torch.unique(
                    endpoint_ids, sorted=True, return_inverse=True
                )
                aggregated = endpoint_states.new_zeros(
                    (account_ids.numel(), endpoint_states.shape[1])
                )
                aggregated.index_add_(0, inverse, endpoint_states)
                counts = torch.bincount(inverse, minlength=account_ids.numel())
                aggregated /= counts.to(dtype=aggregated.dtype)[:, None]
                self.memory.index_copy_(0, account_ids, aggregated)
                self.last_time.index_fill_(0, account_ids, timestamp)

    def reset_state(self) -> None:
        """Clear state before AMLGraphX replays one explicit history sequence."""
        self.memory.zero_()
        self.last_time.zero_()


class JODIEStyleRiskModel(_AccountMemoryModel):
    """Small dynamic account-memory model inspired by JODIE's projection/update path."""

    def __init__(
        self, num_accounts: int, message_dim: int, embedding_dim: int = 32
    ) -> None:
        """Create account memory, a time projection, and a transaction scorer."""
        super().__init__(num_accounts, embedding_dim)
        self.time_projection = nn.Linear(1, embedding_dim)
        self.update = nn.GRUCell(embedding_dim * 2 + message_dim, embedding_dim)
        self.scorer = nn.Sequential(
            nn.Linear(embedding_dim * 2 + message_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, 1),
        )

    def forward(self, batch: TemporalData) -> Tensor:
        """Score each event before its account memories are updated."""
        source_memory, destination_memory = self._candidate_memory(
            batch.src, batch.dst, batch.msg
        )
        projected_source = source_memory + self.time_projection(
            self._elapsed_hours(batch)[:, None]
        )
        message = torch.log1p(batch.msg.abs())
        features = torch.cat((projected_source, destination_memory, message), dim=-1)
        return self.scorer(features).squeeze(-1)

    def _candidate_memory(
        self, src: Tensor, dst: Tensor, message: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Compute differentiable endpoint states without mutating memory."""
        source = self.memory[src]
        destination = self.memory[dst]
        message = torch.log1p(message.abs())
        source_input = torch.cat((source, destination, message), dim=-1)
        destination_input = torch.cat((destination, source, message), dim=-1)
        return (
            self.update(source_input, source),
            self.update(destination_input, destination),
        )


class TGNStyleRiskModel(_AccountMemoryModel):
    """Small memory-and-message account model inspired by a temporal graph network."""

    def __init__(
        self, num_accounts: int, message_dim: int, memory_dim: int = 32
    ) -> None:
        """Create stateful account memory, time encoder, message updater, and scorer."""
        super().__init__(num_accounts, memory_dim)
        self.time_encoder = nn.Sequential(nn.Linear(1, memory_dim), nn.Tanh())
        self.message_function = nn.Linear(memory_dim * 2 + message_dim, memory_dim)
        self.memory_updater = nn.GRUCell(memory_dim, memory_dim)
        self.scorer = nn.Linear(memory_dim * 2 + message_dim, 1)

    def forward(self, batch: TemporalData) -> Tensor:
        """Score events from current memory and elapsed-time encodings."""
        source_memory, destination_memory = self._candidate_memory(
            batch.src, batch.dst, batch.msg
        )
        temporal_source = source_memory + self.time_encoder(
            self._elapsed_hours(batch)[:, None]
        )
        message = torch.log1p(batch.msg.abs())
        return self.scorer(
            torch.cat((temporal_source, destination_memory, message), -1)
        ).squeeze(-1)

    def _candidate_memory(
        self, src: Tensor, dst: Tensor, message: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Compute differentiable endpoint states without mutating memory."""
        source = self.memory[src]
        destination = self.memory[dst]
        message = torch.log1p(message.abs())
        source_message = self.message_function(
            torch.cat((source, destination, message), -1)
        )
        destination_message = self.message_function(
            torch.cat((destination, source, message), -1)
        )
        return (
            self.memory_updater(source_message, source),
            self.memory_updater(destination_message, destination),
        )


def load_events(cache_dir: Path, limit: int) -> TemporalData:
    """Download IBM, retain a bounded chronological sample, and build account events."""
    dataset = load_dataset("ibm-aml", variant="hi-small", cache_dir=cache_dir)
    transactions = temporal_sample(dataset.transactions(), limit)
    return prepare_pyg_graph(
        transactions,
        node_type="account",
        temporal="event_stream",
        features=GraphFeatureSpec(edge_columns=("amount",), label_column="label"),
    )


def slice_events(events: TemporalData, start: int, end: int) -> TemporalData:
    """Slice an ordered event interval while preserving the full account namespace."""
    result = TemporalData(
        src=events.src[start:end],
        dst=events.dst[start:end],
        t=events.t[start:end],
        msg=events.msg[start:end],
        y=events.y[start:end],
    )
    if getattr(events, "x", None) is not None:
        result.x = events.x
    return result


def split_events(
    events: TemporalData,
) -> tuple[TemporalData, TemporalData, TemporalData]:
    """Use chronological 60/20/20 intervals without splitting equal timestamps."""
    count = events.num_events
    train_end = _next_timestamp_boundary(events.t, 3 * count // 5)
    validation_end = _next_timestamp_boundary(events.t, 4 * count // 5)
    if not 0 < train_end < validation_end < count:
        raise ValueError(
            "event stream needs three non-empty timestamp-separated splits"
        )
    return (
        slice_events(events, 0, train_end),
        slice_events(events, train_end, validation_end),
        slice_events(events, validation_end, count),
    )


def _next_timestamp_boundary(event_time: Tensor, index: int) -> int:
    """Move a nominal split end past its complete equal-timestamp group."""
    while (
        index < event_time.numel()
        and index > 0
        and event_time[index] == event_time[index - 1]
    ):
        index += 1
    return index


def run(args: argparse.Namespace) -> None:
    """Create event loaders, run Experiment, and print held-out AML metrics."""
    from amlgraphx.evaluation import Precision, Recall
    from amlgraphx.experiments import BinaryRiskTask, Experiment

    with TemporaryDirectory(prefix="amlgraphx-ibm-events-") as directory:
        events = load_events(Path(directory), args.limit)
        train, validation, test = split_events(events)
        test_history = events.index_select(
            torch.arange(train.num_events + validation.num_events)
        )
        model_type = JODIEStyleRiskModel if args.model == "jodie" else TGNStyleRiskModel
        model = model_type(events.num_nodes, events.msg.shape[1])
        experiment = Experiment(
            model,
            task=BinaryRiskTask(
                "event_stream", "event", target_mask_attr="target_event_mask"
            ),
            metrics={"precision": Precision(), "recall": Recall()},
            trainer_kwargs={"max_epochs": args.epochs, "accelerator": "auto"},
            evaluation_kwargs={"top_fractions": (0.01,)},
        )
        result = experiment.run(
            train_dataloaders=causal_event_stream_loader(train),
            validation_dataloaders=causal_event_stream_loader(
                validation, history=train
            ),
            test_dataloaders=causal_event_stream_loader(test, history=test_history),
        )
    print("Lightning test metrics:", result.test_metrics)
    print("AML risk metrics:", result.risk_metrics)


def parse_args() -> argparse.Namespace:
    """Parse a small default workload suitable for a laptop smoke run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("jodie", "tgn"), default="tgn")
    parser.add_argument("--limit", type=int, default=12_000)
    parser.add_argument("--epochs", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
