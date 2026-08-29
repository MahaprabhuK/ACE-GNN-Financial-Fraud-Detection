import random
import queue
import threading
import time
from datetime import datetime

from src.stream.bank_mapping import resolve_account


# ============================================================
# TRANSACTION STREAM GENERATOR
#
# Simulates a continuous stream of incoming banking
# transactions. Each event wraps a real graph transaction
# with synthetic Indian banking identity information.
# ============================================================

class TransactionStream:

    def __init__(
        self,
        graph,
        seed=42,
        fraud_bias=0.30,
        replay=False,
    ):

        self.graph = graph

        self.random = random.Random(seed)

        self.fraud_bias = fraud_bias

        # ----------------------------------------------------
        # Label pools
        # ----------------------------------------------------

        self.illicit_pool = []
        self.unknown_pool = []

        for node in graph.nodes():

            label = graph.nodes[node].get(
                "label",
                -1,
            )

            if label == 1:
                self.illicit_pool.append(node)

            else:
                self.unknown_pool.append(node)

        # ----------------------------------------------------
        # Replay mode
        #
        # Instead of sampling random transactions, replay the
        # dataset in its true temporal order (time_step 1-49).
        # Within a step, illicit-first bias still applies.
        # ----------------------------------------------------

        self.replay = replay

        self._replay_pointer = 0

        if replay:

            def _sort_key(node):

                return (
                    graph.nodes[node].get("time_step", 0),
                    node,
                )

            ordered = sorted(
                set(self.illicit_pool)
                | set(self.unknown_pool),
                key=_sort_key,
            )

            self.replay_order = ordered

    # --------------------------------------------------------
    # Single event
    # --------------------------------------------------------

    def generate_event(self):

        if self.replay:

            tx_id = self._next_replay_tx()

        else:

            use_illicit = (
                self.random.random() < self.fraud_bias
                and self.illicit_pool
            )

            if use_illicit:

                tx_id = self.random.choice(
                    self.illicit_pool
                )

            else:

                tx_id = self.random.choice(
                    self.unknown_pool
                )

        time_step = self.graph.nodes[tx_id].get(
            "time_step",
            1,
        )

        account = resolve_account(
            tx_id,
            time_step=time_step,
        )

        account["received_at"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        return account

    # --------------------------------------------------------
    # Replay cursor (loops the timeline)
    # --------------------------------------------------------

    def _next_replay_tx(self):

        if self._replay_pointer >= len(self.replay_order):

            self._replay_pointer = 0

        tx_id = self.replay_order[
            self._replay_pointer
        ]

        self._replay_pointer += 1

        return tx_id

    # --------------------------------------------------------
    # Batch generation
    #
    # In replay mode a batch stays inside one time_step so the
    # dashboard shows temporally coherent bursts.
    # --------------------------------------------------------

    def generate_batch(self, size=10):

        if not self.replay:

            return [
                self.generate_event()
                for _ in range(size)
            ]

        events = []

        current_step = None

        while len(events) < size:

            event = self.generate_event()

            step = event.get("time_step")

            if current_step is None:

                current_step = step

            elif step != current_step:

                self._replay_pointer -= 1

                break

            events.append(event)

        return events


# ============================================================
# BACKGROUND STREAM
#
# Pushes generated events into a bounded queue so a
# dashboard can consume them at its own pace.
# ============================================================

class LiveStreamFeed:

    def __init__(
        self,
        graph,
        interval_seconds=2.0,
        queue_size=100,
        seed=42,
        fraud_bias=0.30,
        replay=False,
    ):

        self.stream = TransactionStream(
            graph,
            seed=seed,
            fraud_bias=fraud_bias,
            replay=replay,
        )

        self.interval = interval_seconds

        self.events = queue.Queue(
            maxsize=queue_size
        )

        self._stop = threading.Event()

        self._thread = None

    # --------------------------------------------------------
    # Worker loop
    # --------------------------------------------------------

    def _run(self):

        while not self._stop.is_set():

            event = self.stream.generate_event()

            try:

                self.events.put_nowait(event)

            except queue.Full:

                pass

            time.sleep(self.interval)

    def start(self):

        if self._thread is None:

            self._thread = threading.Thread(
                target=self._run,
                daemon=True,
            )

            self._thread.start()

    def stop(self):

        self._stop.set()

        self._thread = None

    def get_event(self, block=False):

        try:

            return self.events.get(
                block=block
            )

        except queue.Empty:

            return None


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    import pickle
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    GRAPH_PATH = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "transaction_graph.pkl"
    )

    print("=" * 60)
    print("TRANSACTION STREAM TEST")
    print("=" * 60)

    with open(GRAPH_PATH, "rb") as f:
        graph = pickle.load(f)

    stream = TransactionStream(graph)

    events = stream.generate_batch(5)

    for event in events:

        print("\n" + "-" * 60)

        print(f"Tx ID      : {event['tx_id']}")
        print(f"Holder     : {event['holder']}")
        print(f"Amount     : Rs.{event['amount_inr']:,.2f}")
        print(f"Bank       : {event['bank']}")
        print(f"Branch     : {event['branch']} ({event['city']})")

    print("\n" + "=" * 60)
    print("STREAM TEST COMPLETED")
    print("=" * 60)
