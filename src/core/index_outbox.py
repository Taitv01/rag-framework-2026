"""Single-consumer, at-least-once delivery of catalog desired states."""
from contextlib import contextmanager
import os


@contextmanager
def consumer_lock(path):
    """OS lock released on process exit; never expire a live consumer's lease."""
    with open(path, "a+b") as lease:
        if os.name == "nt":
            import msvcrt
            lease.seek(0, 2)
            if lease.tell() == 0:
                lease.write(b"0")
                lease.flush()
            lease.seek(0)
            msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                lease.seek(0)
                msvcrt.locking(lease.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(lease.fileno(), fcntl.LOCK_UN)


class IndexOutboxWorker:
    """A sink must implement idempotent replace(event, bytes) and remove(event).

    Never acknowledge before the sink's durable commit. A crash after commit
    but before ACK replays the event. One catalog owns one sink namespace.
    No SQLite transaction is held during sink I/O. New desired states can be
    published concurrently; eventual consistency, not cross-store atomicity.
    """

    def __init__(self, catalog, sink):
        self.catalog = catalog
        self.sink = sink

    def drain(self, limit=100):
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("Invalid drain limit")
        processed = 0
        with consumer_lock(self.catalog.root / ".index-consumer.lock"):
            for _ in range(limit):
                event = self.catalog.next_index_event()
                if event is None:
                    break
                if event["archived"]:
                    self.sink.remove(event)
                else:
                    content = self.catalog.read(event["logical_key"], event["revision"])
                    self.sink.replace(event, content)
                self.catalog.acknowledge_index_event(event["event_id"])
                processed += 1
        return processed


    def drain_batch(self, limit=1000, batch_size=32):
        """Opt-in batch sink, retaining at-least-once delivery and owner lock."""
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("Invalid drain limit")
        if type(batch_size) is not int or not 1 <= batch_size <= 128:
            raise ValueError("Invalid batch size")
        processed = 0
        with consumer_lock(self.catalog.root / ".index-consumer.lock"):
            while processed < limit:
                events = self.catalog.next_index_batch(min(batch_size, limit - processed))
                if not events:
                    break
                payloads = [(event, None if event["archived"] else self.catalog.read(
                    event["logical_key"], event["revision"])) for event in events]
                receipts = self.sink.apply_batch(payloads)
                self.catalog.complete_index_batch(events, receipts)
                processed += len(events)
        return processed
