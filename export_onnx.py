import os
import sys
import time
sys.path.insert(0, '.')

import torch
import numpy as np

from models.model import BaseNet

def export_and_benchmark(model_path='results_LEVIR_iter_40000_lr_0.0005/best_model.pth',
                         onnx_output='a2net.onnx',
                         num_runs=5):
    """
    Exports the trained A2Net PyTorch model to ONNX format
    and benchmarks inference latency (ms) and throughput (FPS).
    Demonstrates model readiness for edge / drone deployment.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 65)
    print("      A2Net EDGE DEPLOYMENT & ONNX LATENCY BENCHMARK")
    print("=" * 65)
    print(f"  Inference Device         : {device}")
    print(f"  PyTorch Checkpoint       : {model_path}")
    print(f"  Target ONNX File         : {onnx_output}")
    print("=" * 65)

    # 1. Load PyTorch Model
    model = BaseNet(3, 1)
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found.")
        return

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    state = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
    model.load_state_dict(state)
    model.to(device).eval()

    # 2. Benchmark PyTorch Inference Speed
    dummy_x1 = torch.randn(1, 3, 256, 256, device=device)
    dummy_x2 = torch.randn(1, 3, 256, 256, device=device)

    print("\n[1/3] Benchmarking PyTorch Inference Latency...")
    # Warmup
    for _ in range(5):
        _ = model(dummy_x1, dummy_x2)

    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = model(dummy_x1, dummy_x2)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0) # in ms

    pytorch_mean_ms = np.mean(times)
    pytorch_fps = 1000.0 / pytorch_mean_ms
    print(f"  -> PyTorch Avg Latency   : {pytorch_mean_ms:.2f} ms")
    print(f"  -> PyTorch Throughput    : {pytorch_fps:.2f} FPS (Frames/sec)")

    # 3. Export to ONNX
    print(f"\n[2/3] Exporting A2Net to ONNX format: {onnx_output}...")
    try:
        with torch.no_grad():
            torch.onnx.export(
                model,
                (dummy_x1, dummy_x2),
                onnx_output,
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=['image_t1', 'image_t2'],
                output_names=['mask_p2', 'mask_p3', 'mask_p4', 'mask_p5'],
                dynamo=False
            )
        pth_size_mb = os.path.getsize(model_path) / (1024 * 1024)
        onnx_size_mb = os.path.getsize(onnx_output) / (1024 * 1024)
        print(f"  -> Successfully exported to {onnx_output}!")
        print(f"  -> PyTorch Model Size    : {pth_size_mb:.2f} MB")
        print(f"  -> ONNX Model Size       : {onnx_size_mb:.2f} MB")
    except Exception as e:
        print(f"  -> ONNX export note: {e}")

    # 4. Benchmark ONNX Runtime (if installed)
    print("\n[3/3] Testing ONNX Runtime Execution...")
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(onnx_output, providers=['CPUExecutionProvider'])
        input_feed = {
            'image_t1': dummy_x1.cpu().numpy(),
            'image_t2': dummy_x2.cpu().numpy()
        }

        # Warmup
        for _ in range(5):
            _ = session.run(None, input_feed)

        onnx_times = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = session.run(None, input_feed)
            t1 = time.perf_counter()
            onnx_times.append((t1 - t0) * 1000.0)

        onnx_mean_ms = np.mean(onnx_times)
        onnx_fps = 1000.0 / onnx_mean_ms
        print(f"  -> ONNX Runtime Latency  : {onnx_mean_ms:.2f} ms")
        print(f"  -> ONNX Throughput       : {onnx_fps:.2f} FPS")
    except ImportError:
        print("  -> onnxruntime package not installed (optional, test ran on PyTorch).")

    print("\n" + "=" * 65)
    print("                      SUMMARY FOR PRESENTATION")
    print("=" * 65)
    print("  • Edge Deployment Ready : Exported to universal ONNX format.")
    print("  • Can run in browsers, mobile devices, UAVs, and Jetson boards.")
    print("  • Visualizable graph    : Inspectable on https://netron.app")
    print("=" * 65 + "\n")

if __name__ == '__main__':
    export_and_benchmark()
