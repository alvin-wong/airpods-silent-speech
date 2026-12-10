"""Small runtime/memory report and a short, warmed-up inference benchmark."""

from itertools import islice
import resource
import sys
from time import perf_counter

import torch
from torch.utils.data import DataLoader


class PerformanceReport:
    def __init__(self, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.started = perf_counter()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def finish(self, model, dataset, predict, batch_size=16):
        """Time up to three test batches, excluding loading and one warmup.

        Latency is batch time divided by utterances (amortized at batch_size).
        Timed work includes transfer, forward/generation, and token selection.
        Host peak RSS covers the process lifetime, including dataset loading;
        CUDA peak allocation covers this run. Worker-process RAM is excluded.
        """
        elapsed = count = batches = 0
        if dataset is not None:
            loader = DataLoader(dataset, batch_size=batch_size, collate_fn=dataset.collate_fn)
            was_training = model.training
            model.eval()
            try:
                with torch.inference_mode():
                    for batch in islice(loader, 3):
                        def inference():
                            acc, gyro = (batch[s].to(self.device) for s in ("accelerometer", "gyroscope"))
                            lengths = torch.tensor([m["imu_length"] for m in batch["metadata"]], device=self.device)
                            return predict(model, acc, gyro, lengths)
                        if batches == 0:
                            inference()
                        self.synchronize()
                        start = perf_counter()
                        inference()
                        self.synchronize()
                        elapsed += perf_counter() - start
                        count += len(batch["metadata"])
                        batches += 1
            finally:
                model.train(was_training)
        self.synchronize()
        metrics = {
            "runtime_seconds": perf_counter() - self.started,
            "peak_process_ram_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
                1024 * 1024 if sys.platform == "darwin" else 1024),
            "peak_cuda_allocated_mb": (torch.cuda.max_memory_allocated(self.device) / 1024**2
                                       if self.device.type == "cuda" else None),
            "inference_ms_per_utterance": elapsed * 1000 / count if count else None,
            "inference_benchmark_utterances": count,
            "inference_batch_size": batch_size,
        }
        print(f"Runtime (setup + training + evaluation + benchmark): {metrics['runtime_seconds']:.2f} s")
        if count:
            print(f"Test inference: {metrics['inference_ms_per_utterance']:.2f} ms/utterance "
                  f"(amortized, batch size {batch_size}, {count} utterances; one warmup)")
        print(f"Peak process RAM (lifetime, excluding workers): {metrics['peak_process_ram_mb']:.1f} MiB")
        if self.device.type == "cuda":
            print(f"Peak CUDA allocation (run): {metrics['peak_cuda_allocated_mb']:.1f} MiB")
        return metrics
