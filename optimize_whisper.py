"""
=============================================================================
  Whisper Medical Model Optimization Pipeline
  Quantization (Dynamic INT8) + Pruning (Unstructured L1 30%) + ONNX Export
=============================================================================

This script optimizes a fine-tuned Whisper medical model through three
complementary techniques:
  1. Pruning: Unstructured L1 pruning at 30% sparsity on Linear layers
  2. Quantization: PyTorch Dynamic INT8 quantization
  3. ONNX Export + ONNX Quantization for production deployment

Author: Rayen Hizaoui
Date: 2026-04-19
"""

import os
import sys
import time
import json
import gc
import warnings
import logging
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import numpy as np

from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperConfig,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ===========================================================================
#  Configuration
# ===========================================================================
MODEL_PATH = r"C:\Users\rayen\Desktop\quantization & pruning\whisper-medwhisper-medical-merged"
OUTPUT_DIR = r"C:\Users\rayen\Desktop\quantization & pruning"
PRUNING_AMOUNT = 0.30  # 30% sparsity
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def cleanup_memory():
    """Aggressively free memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_dir_size_mb(path):
    """Calculate total size of a directory in MB."""
    total = 0
    for dirpath, dirnames, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.exists(fp):
                total += os.path.getsize(fp)
    return total / (1024 * 1024)


def count_parameters(model):
    """Count total and non-zero parameters."""
    total = 0
    nonzero = 0
    for p in model.parameters():
        total += p.numel()
        nonzero += torch.count_nonzero(p).item()
    return total, nonzero


def count_zero_parameters(model):
    """Count zero-valued parameters (pruned)."""
    total = 0
    zeros = 0
    for p in model.parameters():
        total += p.numel()
        zeros += (p == 0).sum().item()
    return total, zeros


# ===========================================================================
#  STEP 1: PRUNING (Unstructured L1 - 30%)
# ===========================================================================
def apply_pruning(model_path, output_path, amount=0.30):
    """
    Apply unstructured L1 pruning to all Linear layers.
    
    Unstructured L1 pruning removes individual weights with the smallest
    magnitude, creating sparse weight matrices. This reduces the effective
    number of parameters without changing the model architecture.
    """
    logger.info("=" * 70)
    logger.info("STEP 1: PRUNING (Unstructured L1 - %.0f%%)" % (amount * 100))
    logger.info("=" * 70)

    logger.info(f"Loading model from {model_path}...")
    model = WhisperForConditionalGeneration.from_pretrained(model_path)
    model.eval()

    # Count parameters before pruning
    total_before, nonzero_before = count_parameters(model)
    logger.info(f"Parameters before pruning: {total_before:,} total, {nonzero_before:,} non-zero")

    # Identify Linear layers to prune
    layers_to_prune = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            layers_to_prune.append((module, "weight"))

    logger.info(f"Found {len(layers_to_prune)} Linear layers to prune")

    # Apply L1 unstructured pruning
    logger.info(f"Applying L1 unstructured pruning at {amount*100:.0f}% sparsity...")
    for module, param_name in layers_to_prune:
        prune.l1_unstructured(module, name=param_name, amount=amount)

    # Make pruning permanent (remove masks, apply zeros permanently)
    logger.info("Making pruning permanent...")
    for module, param_name in layers_to_prune:
        prune.remove(module, param_name)

    # Count parameters after pruning
    total_after, zeros_after = count_zero_parameters(model)
    sparsity = zeros_after / total_after * 100

    logger.info(f"Parameters after pruning: {total_after:,} total, {zeros_after:,} zeros")
    logger.info(f"Achieved sparsity: {sparsity:.2f}%")

    # Save pruned model
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path)

    # Copy processor files
    processor = WhisperProcessor.from_pretrained(model_path)
    processor.save_pretrained(output_path)

    pruned_size = get_dir_size_mb(output_path)
    logger.info(f"Pruned model saved to {output_path} ({pruned_size:.1f} MB)")

    # Free memory
    del model, processor
    cleanup_memory()

    return {
        "total_params": total_after,
        "zero_params": zeros_after,
        "sparsity_pct": round(sparsity, 2),
        "size_mb": round(pruned_size, 1),
    }


# ===========================================================================
#  STEP 2: DYNAMIC QUANTIZATION (INT8)
# ===========================================================================
def apply_dynamic_quantization(model_path, output_path):
    """
    Apply PyTorch dynamic quantization (INT8) to Linear layers.
    
    Dynamic quantization converts float32 weights to int8 at save time,
    and quantizes activations dynamically during inference. This provides
    ~4x model size reduction and faster CPU inference.
    """
    logger.info("=" * 70)
    logger.info("STEP 2: DYNAMIC QUANTIZATION (INT8)")
    logger.info("=" * 70)

    logger.info(f"Loading model from {model_path}...")
    model = WhisperForConditionalGeneration.from_pretrained(model_path)
    model.eval()
    model.to("cpu")  # Quantization works on CPU

    original_size = get_dir_size_mb(model_path)
    logger.info(f"Original model size: {original_size:.1f} MB")

    # Apply dynamic quantization to Linear layers
    logger.info("Applying dynamic INT8 quantization to Linear layers...")
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )

    # Save the quantized model
    os.makedirs(output_path, exist_ok=True)
    quantized_state_path = os.path.join(output_path, "quantized_model.pt")
    torch.save(quantized_model.state_dict(), quantized_state_path)

    # Save config and processor
    config = WhisperConfig.from_pretrained(model_path)
    config.save_pretrained(output_path)

    processor = WhisperProcessor.from_pretrained(model_path)
    processor.save_pretrained(output_path)

    # Save quantization metadata
    quant_meta = {
        "quantization_type": "dynamic_int8",
        "target_layers": "nn.Linear",
        "original_dtype": "float32",
        "quantized_dtype": "qint8",
        "framework": "pytorch",
        "torch_version": torch.__version__,
    }
    with open(os.path.join(output_path, "quantization_config.json"), "w") as f:
        json.dump(quant_meta, f, indent=2)

    quantized_size = get_dir_size_mb(output_path)
    compression = original_size / quantized_size if quantized_size > 0 else 0

    logger.info(f"Quantized model saved to {output_path}")
    logger.info(f"Quantized size: {quantized_size:.1f} MB (compression: {compression:.1f}x)")

    # Free memory
    del model, quantized_model, processor
    cleanup_memory()

    return {
        "original_size_mb": round(original_size, 1),
        "quantized_size_mb": round(quantized_size, 1),
        "compression_ratio": round(compression, 2),
    }


# ===========================================================================
#  STEP 3: ONNX EXPORT + ONNX QUANTIZATION
# ===========================================================================
def export_onnx_and_quantize(model_path, output_path):
    """
    Export encoder to ONNX format and apply ONNX quantization.
    Uses torch.onnx.export for the encoder component.
    """
    from onnxruntime.quantization import quantize_dynamic, QuantType

    logger.info("=" * 70)
    logger.info("STEP 3: ONNX EXPORT + QUANTIZATION")
    logger.info("=" * 70)

    os.makedirs(output_path, exist_ok=True)

    logger.info("Loading model for ONNX export...")
    model = WhisperForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.float32
    )
    model.eval()
    model.to("cpu")

    processor = WhisperProcessor.from_pretrained(model_path)

    # --- Export Encoder ---
    logger.info("Exporting encoder to ONNX...")
    encoder = model.get_encoder()
    encoder.eval()

    dummy_input = torch.randn(1, 80, 3000)

    encoder_onnx_path = os.path.join(output_path, "encoder_model.onnx")
    with torch.no_grad():
        torch.onnx.export(
            encoder,
            dummy_input,
            encoder_onnx_path,
            opset_version=14,
            input_names=["input_features"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_features": {0: "batch_size"},
                "last_hidden_state": {0: "batch_size"},
            },
        )

    fp32_size = os.path.getsize(encoder_onnx_path) / (1024 * 1024)
    logger.info(f"ONNX encoder FP32 size: {fp32_size:.1f} MB")

    # Free model from memory before quantization
    del model, encoder
    cleanup_memory()

    # Quantize encoder
    logger.info("Applying ONNX dynamic quantization to encoder...")
    encoder_quant_path = os.path.join(output_path, "encoder_model_quantized.onnx")
    quantize_dynamic(
        encoder_onnx_path,
        encoder_quant_path,
        weight_type=QuantType.QInt8,
    )

    int8_size = os.path.getsize(encoder_quant_path) / (1024 * 1024)
    logger.info(f"ONNX encoder INT8 size: {int8_size:.1f} MB")

    # Save processor and config
    processor.save_pretrained(output_path)
    config = WhisperConfig.from_pretrained(model_path)
    config.save_pretrained(output_path)

    # Save metadata
    onnx_meta = {
        "export_method": "torch.onnx.export",
        "exported_components": ["encoder"],
        "opset_version": 14,
        "quantization": "dynamic_int8",
        "onnxruntime_version": "1.23.2",
        "note": "Encoder exported to ONNX with INT8 quantization for optimized inference.",
    }
    with open(os.path.join(output_path, "onnx_export_config.json"), "w") as f:
        json.dump(onnx_meta, f, indent=2)

    del processor
    cleanup_memory()

    return {
        "method": "torch.onnx.export",
        "onnx_fp32_encoder_mb": round(fp32_size, 1),
        "onnx_int8_encoder_mb": round(int8_size, 1),
        "compression_ratio": round(fp32_size / int8_size, 2) if int8_size > 0 else 0,
    }


# ===========================================================================
#  STEP 4: BENCHMARK
# ===========================================================================
def benchmark_inference(model_path, label="Original", num_runs=3):
    """Benchmark inference speed with a synthetic audio input."""
    logger.info(f"Benchmarking [{label}]...")

    try:
        model = WhisperForConditionalGeneration.from_pretrained(model_path)
        processor = WhisperProcessor.from_pretrained(model_path)
        model.eval()
        model.to("cpu")

        # Create synthetic audio (5 seconds at 16kHz)
        sample_rate = 16000
        duration = 5
        audio = np.random.randn(sample_rate * duration).astype(np.float32) * 0.01

        input_features = processor(
            audio, sampling_rate=sample_rate, return_tensors="pt"
        ).input_features

        # Warmup
        with torch.no_grad():
            _ = model.generate(input_features, max_new_tokens=10)

        # Timed runs
        times = []
        for i in range(num_runs):
            start = time.perf_counter()
            with torch.no_grad():
                generated_ids = model.generate(input_features, max_new_tokens=50)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        avg_time = np.mean(times)
        std_time = np.std(times)

        transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        logger.info(f"  [{label}] Avg inference: {avg_time:.3f}s +/- {std_time:.3f}s")
        logger.info(f"  [{label}] Sample output: '{transcription[:80]}'")

        del model, processor
        cleanup_memory()

        return {
            "avg_time_s": round(avg_time, 3),
            "std_time_s": round(std_time, 3),
            "sample_output": transcription[:100],
        }
    except Exception as e:
        logger.warning(f"  [{label}] Benchmark failed: {e}")
        cleanup_memory()
        return {"avg_time_s": -1, "error": str(e)}


# ===========================================================================
#  STEP 5: GENERATE REPORT
# ===========================================================================
def generate_report(results, report_path):
    """Generate a comprehensive optimization report."""
    logger.info("=" * 70)
    logger.info("GENERATING OPTIMIZATION REPORT")
    logger.info("=" * 70)

    lines = []
    lines.append("=" * 70)
    lines.append("  WHISPER MEDICAL MODEL - OPTIMIZATION REPORT")
    lines.append("  Generated: {}".format(datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
    lines.append("=" * 70)
    lines.append("")

    # Original model info
    orig = results.get("original", {})
    lines.append("1. ORIGINAL MODEL")
    lines.append("-" * 40)
    lines.append("   Path: {}".format(MODEL_PATH))
    lines.append("   Size: {} MB".format(orig.get('size_mb', 'N/A')))
    lines.append("   Parameters: {:,}".format(orig.get('total_params', 0)))
    lines.append("   Dtype: float32")
    lines.append("")

    # Pruning results
    pr = results.get("pruning", {})
    lines.append("2. PRUNING RESULTS (Unstructured L1 - {:.0f}%)".format(PRUNING_AMOUNT * 100))
    lines.append("-" * 40)
    lines.append("   Total params:  {:,}".format(pr.get('total_params', 0)))
    lines.append("   Zero params:   {:,}".format(pr.get('zero_params', 0)))
    lines.append("   Sparsity:      {}%".format(pr.get('sparsity_pct', 'N/A')))
    lines.append("   Size on disk:  {} MB".format(pr.get('size_mb', 'N/A')))
    lines.append("")

    # Quantization results
    qt = results.get("quantization", {})
    lines.append("3. DYNAMIC QUANTIZATION (INT8)")
    lines.append("-" * 40)
    lines.append("   Original size:    {} MB".format(qt.get('original_size_mb', 'N/A')))
    lines.append("   Quantized size:   {} MB".format(qt.get('quantized_size_mb', 'N/A')))
    lines.append("   Compression:      {}x".format(qt.get('compression_ratio', 'N/A')))
    lines.append("")

    # ONNX results
    ox = results.get("onnx", {})
    lines.append("4. ONNX EXPORT + QUANTIZATION")
    lines.append("-" * 40)
    lines.append("   Export method:       {}".format(ox.get('method', 'N/A')))
    if "onnx_fp32_encoder_mb" in ox:
        lines.append("   Encoder FP32 size:   {} MB".format(ox['onnx_fp32_encoder_mb']))
        lines.append("   Encoder INT8 size:   {} MB".format(ox['onnx_int8_encoder_mb']))
    lines.append("   Compression:         {}x".format(ox.get('compression_ratio', 'N/A')))
    lines.append("")

    # Benchmark results
    lines.append("5. INFERENCE BENCHMARK (CPU, 5s synthetic audio)")
    lines.append("-" * 40)
    for label in ["original", "pruned"]:
        bm = results.get("benchmark_{}".format(label), {})
        if bm.get("avg_time_s", -1) > 0:
            lines.append("   [{}] {:.3f}s +/- {:.3f}s".format(
                label.upper(), bm['avg_time_s'], bm['std_time_s']))
        elif "error" in bm:
            lines.append("   [{}] Failed: {}".format(label.upper(), bm['error']))
    lines.append("")

    # Summary table
    lines.append("6. SUMMARY")
    lines.append("-" * 40)
    lines.append("   {:<25} {:<12} {:<15}".format("Variant", "Size (MB)", "Compression"))
    lines.append("   {} {} {}".format("-" * 25, "-" * 12, "-" * 15))
    lines.append("   {:<25} {:<12} {:<15}".format(
        "Original (FP32)", orig.get('size_mb', '?'), "1.0x"))
    lines.append("   {:<25} {:<12} {:<15}".format(
        "Pruned (30%)", pr.get('size_mb', '?'), "~1.0x (sparse)"))
    lines.append("   {:<25} {:<12} {:<15}".format(
        "Quantized INT8", qt.get('quantized_size_mb', '?'),
        "{}x".format(qt.get('compression_ratio', '?'))))
    if "onnx_int8_encoder_mb" in ox:
        lines.append("   {:<25} {:<12} {:<15}".format(
            "ONNX INT8 (encoder)", ox.get('onnx_int8_encoder_mb', '?'),
            "{}x".format(ox.get('compression_ratio', '?'))))
    lines.append("")
    lines.append("=" * 70)

    report = "\n".join(lines)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print("\n" + report)
    logger.info("Report saved to {}".format(report_path))
    return report


# ===========================================================================
#  MAIN PIPELINE
# ===========================================================================
def main():
    logger.info("Starting Whisper Medical Model Optimization Pipeline")
    logger.info("   Model: %s", MODEL_PATH)
    logger.info("   Device: %s", DEVICE)
    logger.info("   Pruning amount: %.0f%%", PRUNING_AMOUNT * 100)
    logger.info("")

    results = {}

    # Original model stats
    original_size = get_dir_size_mb(MODEL_PATH)
    model_tmp = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH)
    total_params, _ = count_parameters(model_tmp)
    del model_tmp
    cleanup_memory()

    results["original"] = {
        "size_mb": round(original_size, 1),
        "total_params": total_params,
    }
    logger.info("Original model: %.1f MB, %s params", original_size, f"{total_params:,}")

    # ---- Step 1: Pruning ----
    pruned_path = os.path.join(OUTPUT_DIR, "whisper-medical-pruned")
    results["pruning"] = apply_pruning(MODEL_PATH, pruned_path, PRUNING_AMOUNT)

    # ---- Step 2: Dynamic Quantization ----
    quantized_path = os.path.join(OUTPUT_DIR, "whisper-medical-quantized-int8")
    results["quantization"] = apply_dynamic_quantization(MODEL_PATH, quantized_path)

    # ---- Step 3: ONNX Export + Quantization ----
    onnx_path = os.path.join(OUTPUT_DIR, "whisper-medical-onnx")
    try:
        results["onnx"] = export_onnx_and_quantize(MODEL_PATH, onnx_path)
    except Exception as e:
        logger.error("ONNX export failed: %s", str(e))
        results["onnx"] = {"method": "failed", "error": str(e)}

    # ---- Step 4: Benchmark ----
    logger.info("=" * 70)
    logger.info("STEP 4: INFERENCE BENCHMARK")
    logger.info("=" * 70)

    results["benchmark_original"] = benchmark_inference(MODEL_PATH, "Original")
    results["benchmark_pruned"] = benchmark_inference(pruned_path, "Pruned")

    # ---- Step 5: Report ----
    report_path = os.path.join(OUTPUT_DIR, "optimization_report.txt")
    generate_report(results, report_path)

    # Save full results as JSON
    results_json_path = os.path.join(OUTPUT_DIR, "optimization_results.json")
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info("Full results saved to %s", results_json_path)
    logger.info("Optimization pipeline complete!")


if __name__ == "__main__":
    main()
