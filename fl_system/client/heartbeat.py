import threading
import time
import logging
from typing import Optional


class HeartbeatThread(threading.Thread):
    """Client-side heartbeat thread.

    Notes:
    - Avoids calling `client.is_connected()` inside the loop to prevent
      network-side effects (connection test messages). Instead checks the
      lightweight `client.connected` flag managed by the client connection logic.
    - Honors `client._suppress_heartbeat` to skip heartbeats during transfers.
    """

    def __init__(self, client, interval: float = 5.0):
        super().__init__(name="ClientHeartbeat")
        self.client = client
        self.interval = interval
        self.running = False
        self.daemon = True
        self.logger = logging.getLogger('fl_client')
        self.stop_event: Optional[threading.Event] = threading.Event()

    def run(self) -> None:
        self.running = True
        consecutive_failures = 0
        max_failures = 3

        self.logger.info("[HEARTBEAT] Starting heartbeat thread")

        # Main loop: rely on the client's `connected` flag to avoid side-effecting checks
        while self.running and getattr(self.client, 'connected', False):
            try:
                # Skip heartbeats when a transfer is in progress
                if not getattr(self.client, '_suppress_heartbeat', False):
                    self.logger.debug("[HEARTBEAT] Attempting to send heartbeat...")
                    success = False
                    try:
                        success = self.client.send_heartbeat()
                    except Exception as e:
                        # Log low-level errors but allow retry logic below
                        self.logger.exception("[HEARTBEAT] Exception while sending heartbeat")

                    if not success:
                        consecutive_failures += 1
                        self.logger.warning(
                            "[HEARTBEAT] Failed to send heartbeat. Failure count: %d/%d",
                            consecutive_failures,
                            max_failures,
                        )

                        if consecutive_failures >= max_failures:
                            self.logger.error("[HEARTBEAT] Maximum consecutive failures reached. Stopping heartbeat thread.")
                            break
                    else:
                        if consecutive_failures > 0:
                            self.logger.info("[HEARTBEAT] Successfully sent after previous failures")
                        else:
                            self.logger.debug("[HEARTBEAT] Successfully sent")
                        consecutive_failures = 0
                else:
                    self.logger.debug("[HEARTBEAT] Suppressed - transfer in progress")

                # Wait with event so stop() can interrupt sleep
                if self.stop_event is not None:
                    self.stop_event.wait(self.interval)
                else:
                    time.sleep(self.interval)

            except Exception:
                self.logger.exception("[HEARTBEAT] Unhandled error in heartbeat loop")
                break

        self.running = False

    def stop(self) -> None:
        self.running = False
        if self.stop_event is not None:
            self.stop_event.set()