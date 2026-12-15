"""Isolated diagnostic overlay. Public fixtures only. Keep tensors and logs private."""
from pathlib import Path
import shutil
import argparse


def replace(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError("unexpected encoder source")
    text = text.replace(old, new)
    compile(text, str(path), "exec")
    path.write_text(text)


def build(src, dst, single=False):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    base = dst / "models/qwen3_asr"
    svc = base / "encoder_service.py"
    graph = base / "encoder_cuda_graph.py"
    if single:
        replace(svc, "    USE_DEFAULT_CUDA_STREAM = False", "    USE_DEFAULT_CUDA_STREAM = True")
    replace(svc, "    def batch_context(self) -> Iterator[None]:", """
    def batch_context(self) -> Iterator[None]:
        import os
        from pathlib import Path
        phase = (Path(os.environ["EMBED_DIR"]) / "mode").read_text().strip()
        if phase.startswith(("shared-", "dedicated-")):
            if not hasattr(self, "_dedicated"):
                self._dedicated = self.stream
            self.stream = (torch.cuda.default_stream(self.device)
                           if phase.startswith("shared-") else self._dedicated)""")
    replace(svc, "        return self.model.get_audio_feature(items)", '''
        import os
        from pathlib import Path
        directory = Path(os.environ["EMBED_DIR"])
        self._phase = (directory / "mode").read_text().strip()
        if self._phase not in ("base-a", "base-b", "zero-a", "fixed-a", "sync-a", "fence-a",
                                "single-a", "single-b", "dedicated-a", "dedicated-b",
                                "shared-a", "shared-b"):
            raise ValueError("unexpected phase")
        runner = self.model.encoder_graph_runner
        runner._phase = self._phase
        runner._seen = []
        self._features = [(item.audio_fingerprint, item.feature.detach().clone()) for item in items]
        return self.model.get_audio_feature(items)''')
    replace(svc, "        return [part.clone() for part in parts]", '''
        result = [part.clone() for part in parts]
        self._saved = result
        return result''')
    replace(svc, "    def synchronize_batch(self) -> None:\n        if self.stream is not None:\n            self.stream.synchronize()", '''
    def synchronize_batch(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()
        if hasattr(self, "_saved"):
            import os
            from pathlib import Path
            root = Path(os.environ["EMBED_DIR"]) / self._phase
            root.mkdir(exist_ok=True)
            counter = getattr(self, "_count", 0)
            self._count = counter + 1
            torch.save(([(str(k), f.cpu(), y.cpu()) for (k, f), y in zip(self._features, self._saved)],
                        self.model.encoder_graph_runner._seen), root / f"{counter:05}.pt")
            del self._saved''')
    replace(graph, "        for bucket_size in self.buckets:\n            if bucket_size < total:", """
        for bucket_size in self.buckets:
            if getattr(self, "_phase", "").startswith("fixed-") and bucket_size < 1024:
                continue
            if bucket_size < total:""")
    replace(graph, "        entry.hidden_states[:total].copy_(hidden_states)", '''
        mode = getattr(self, "_phase", "base").split("-")[0]
        if mode == "zero":
            entry.hidden_states[total:].zero_()
        if mode == "sync":
            torch.cuda.synchronize()
        entry.hidden_states[:total].copy_(hidden_states)''')
    replace(graph, "        return out[:total].clone()", '''
        result = out[:total].clone()
        if mode == "sync":
            torch.cuda.synchronize()
        if hasattr(self, "_seen"):
            self._seen.append((bucket_size, window_lens, hidden_states.clone(), result.clone()))
        return result''')
    replace(graph, "        entry.graph.replay()", '''
        if getattr(self, "_phase", "").startswith("fence-"):
            torch.cuda.current_stream().synchronize()
        entry.graph.replay()''')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--default-stream", action="store_true")
    args = parser.parse_args()
    if args.src.resolve() in args.dst.resolve().parents:
        parser.error("use a fresh directory outside the source tree")
    build(args.src, args.dst, args.default_stream)
