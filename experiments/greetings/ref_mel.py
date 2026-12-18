"""Checkpoint processor parity at unit 10, CPU only (Transformers 4.51.0)."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module


def target_mel(processor, wave):
    processor.set_streaming_mode(
        mode="exact", chunk_ms=1000, first_chunk_ms=1035,
        cnn_redundancy_ms=20, enable_sliding_window=True,
        slide_trigger_seconds=30.0, slide_stride_seconds=10.0,
    )
    processor.reset_streaming()
    pending = np.zeros(0, dtype=np.float32)
    for unit in range(11):
        pending = np.concatenate((pending, wave[unit * 16000:(unit + 1) * 16000]))
        if unit == 0:
            pending = np.concatenate((np.zeros(max(16560 - len(pending), 0),
                                               dtype=np.float32), pending))
        need = processor.get_streaming_chunk_size()
        result, _ = processor.process_audio_streaming(
            pending[:need], return_batch_feature=False
        )
        consumed = (int(processor.get_streaming_config().get("effective_first_chunk_ms", 1035) * 16)
                    if unit == 0 else 16000)
        pending = pending[consumed:]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local public MiniCPM-o checkpoint directory")
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    cls = get_class_from_dynamic_module(
        "processing_minicpmo.MiniCPMOProcessor", args.model, local_files_only=True
    )
    processor = cls.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    processor.tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    for index in (0, 1):
        wave, rate = sf.read(args.inputs / f"mel{index}.wav", dtype="int16")
        if rate != 16000 or wave.shape != (512000,):
            raise ValueError("Expected 32 seconds of mono 16 kHz PCM")
        result = target_mel(processor, wave.astype(np.float32) / 32768)
        digest = hashlib.sha256(result.contiguous().view(torch.uint8).numpy().tobytes())
        print("REFMEL", index, tuple(result.shape), digest.hexdigest(), flush=True)
