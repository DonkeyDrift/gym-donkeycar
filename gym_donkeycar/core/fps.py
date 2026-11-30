import time


class FPSTimer:
    """
    Every N on_frame events, give the average iterations per interval.
    """

    def __init__(self, N: int = 100):
        if N <= 0:
            raise ValueError("N must be positive")
        self.last_time = time.monotonic()
        self.iter = 0
        self.N = N

    def reset(self) -> None:
        self.last_time = time.monotonic()
        self.iter = 0

    def on_frame(self) -> None:
        self.iter += 1
        if self.iter == self.N:
            current_time = time.monotonic()
            elapsed = current_time - self.last_time
            if elapsed > 0:
                print(f"fps {float(self.N) / elapsed:.2f}")
            else:
                print("fps 0.00")
            self.last_time = current_time
            self.iter = 0
