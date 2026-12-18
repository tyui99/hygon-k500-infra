"""Compare PyTorch device copy with the DTK HIP peer-copy API."""
import ctypes
from ctypes import c_int, c_size_t, c_uint, c_void_p

import torch

from bench import devices, emit, metrics, timed

hip = ctypes.CDLL("libamdhip64.so")
hip.hipDeviceEnablePeerAccess.argtypes = [c_int, c_uint]
hip.hipMemcpyPeerAsync.argtypes = [c_void_p, c_int, c_void_p, c_int, c_size_t, c_void_p]
hip.hipGetErrorString.argtypes = [c_int]
hip.hipGetErrorString.restype = ctypes.c_char_p


def check(status, already_enabled=False):
    if status == 0:
        return
    reason = hip.hipGetErrorString(status).decode()
    if already_enabled and "already enabled" in reason.lower():
        return
    raise RuntimeError(f"HIP {status}: {reason}")


def synchronize():
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)


if __name__ == "__main__":
    devices()
    for source, target in ((0, 1), (1, 0)):
        with torch.cuda.device(source):
            if not torch.cuda.can_device_access_peer(source, target):
                raise RuntimeError("Peer access unavailable")
            check(hip.hipDeviceEnablePeerAccess(target, 0), already_enabled=True)
            stream = torch.cuda.current_stream(source).cuda_stream
            for size in (4, 65536, 1048576, 16777216, 67108864):
                src = torch.arange(size // 4, dtype=torch.int32, device=f"cuda:{source}")
                dst = torch.empty_like(src, device=f"cuda:{target}")

                def device_copy():
                    dst.copy_(src, non_blocking=True)

                def peer_copy():
                    check(hip.hipMemcpyPeerAsync(dst.data_ptr(), target, src.data_ptr(),
                                                 source, size, stream))

                samples = {"device_copy": [], "hip_peer": []}
                for path, fn in (("device_copy", device_copy), ("hip_peer", peer_copy),
                                 ("hip_peer", peer_copy), ("device_copy", device_copy)):
                    samples[path].extend(timed(fn, synchronize, 20))
                    src.add_(1)
                    synchronize()
                    fn()
                    synchronize()
                    if not torch.equal(src.cpu(), dst.cpu()):
                        raise RuntimeError(f"{path} data mismatch")
                for name, times in samples.items():
                    emit(path=name, source=source, target=target, bytes=size,
                         **metrics(times, size))
