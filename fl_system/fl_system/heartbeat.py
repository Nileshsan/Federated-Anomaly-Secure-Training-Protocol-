import threading
import time
from typing import Optional, Dict, Any


class HeartbeatManager:
    """Simple heartbeat manager used by the server to monitor client liveness.

    This class is intentionally small and thread-safe. It records last-seen
    timestamps per client and periodically removes clients that have timed out.
    Optionally it can push a notification into an external message queue when
    a client is considered dead.
    """

    def __init__(self, interval: float = 1.0, timeout: float = 30.0):
        self.interval = interval
        self.timeout = timeout
        self.client_times: Dict[str, float] = {}
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        self._message_queue = None
        self._queue_lock = None

    def start(self) -> None:
        if not self.running:
            self.running = True
            self.thread = threading.Thread(target=self._heartbeat_loop, name="HeartbeatManager")
            self.thread.daemon = True
            self.thread.start()

    def stop(self) -> None:
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)

    def update_client(self, client_id: str) -> None:
        with self.lock:
            self.client_times[client_id] = time.time()

    def remove_client(self, client_id: str) -> None:
        with self.lock:
            self.client_times.pop(client_id, None)

    def is_client_alive(self, client_id: str) -> bool:
        with self.lock:
            last = self.client_times.get(client_id)
            if last is None:
                return False
            return (time.time() - last) < self.timeout

    def _heartbeat_loop(self) -> None:
        while self.running:
            time.sleep(self.interval)
            now = time.time()
            dead = []
            with self.lock:
                for cid, t in list(self.client_times.items()):
                    if (now - t) > self.timeout:
                        dead.append(cid)

            for cid in dead:
                # remove first to avoid repeated notifications
                self.remove_client(cid)
                if self._message_queue is not None and self._queue_lock is not None:
                    try:
                        with self._queue_lock:
                            self._message_queue.append({
                                'type': 'client_dead',
                                'client_id': cid,
                                'timestamp': time.time(),
                            })
                    except Exception:
                        # Do not let notification failures stop the loop
                        pass

    def set_message_queue(self, message_queue, queue_lock) -> None:
        """Provide an external list-like queue and a lock for notifications."""
        self._message_queue = message_queue
        self._queue_lock = queue_lock