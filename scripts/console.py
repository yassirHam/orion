"""Serve the local ORION inspection console using a trusted baseline run."""
import argparse
import io
import json
import math
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import yaml
from PIL import Image

from orion.data import build_transforms
from orion.model import build_model

STATIC = Path(__file__).resolve().parents[1] / "console"


def handler(run):
    config = yaml.safe_load((run / "config.yaml").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    model = build_model(config["model"]["name"], num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    transform = build_transforms(config["dataset"]["image_size"], False)
    graphrag_cache: dict = {}
    graphrag_lock = threading.Lock()

    def _get_graphrag():
        if "pipe" not in graphrag_cache:
            with graphrag_lock:
                if "pipe" not in graphrag_cache:
                    from orion.graphrag.pipeline import GraphRAGPipeline
                    from orion.kg.builder import build_industrial_kg

                    corpus = build_industrial_kg(seed=0, n_incidents_per_fault=30, backend="networkx")
                    graphrag_cache["corpus"] = corpus
                    graphrag_cache["pipe"] = GraphRAGPipeline(corpus.store, corpus.documents, seed=0)
        return graphrag_cache["pipe"], graphrag_cache["corpus"]

    class Console(SimpleHTTPRequestHandler):
        def __init__(self, *args):
            super().__init__(*args, directory=str(STATIC))

        def reply(self, data):
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/model":
                self.reply(dict(name=config["model"]["name"], dataset=config["dataset"]["category"],
                                metrics=metrics, seed=config["train"]["seed"]))
            elif self.path == "/kg/stats":
                _, corpus = _get_graphrag()
                self.reply(corpus.store.stats())
            else:
                super().do_GET()

        @torch.inference_mode()
        def do_POST(self):
            if self.path == "/diagnose" and self.headers.get("X-Orion") == "diagnose":
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 64 * 1024:
                        return self.send_error(413)
                    payload = json.loads(self.rfile.read(size).decode("utf-8"))
                    if not isinstance(payload, dict):
                        return self.send_error(400)
                    query = str(payload.get("query", "")).strip()
                    if not query:
                        return self.send_error(400)
                    mode = str(payload.get("mode", "graphrag"))
                    if mode not in {"dense_rag", "kg_only", "graphrag"}:
                        return self.send_error(400)
                    raw_vis = payload.get("vision_score")
                    raw_rul = payload.get("rul_cycles")
                    vision_score = float(raw_vis) if raw_vis is not None else None
                    rul_cycles = float(raw_rul) if raw_rul is not None else None
                    if (vision_score is not None and not math.isfinite(vision_score)) or (
                        rul_cycles is not None and not math.isfinite(rul_cycles)
                    ):
                        return self.send_error(400)
                except (ValueError, UnicodeDecodeError, TypeError):
                    return self.send_error(400)
                pipe, _ = _get_graphrag()
                rep = pipe.diagnose(
                    query=query,
                    mode=mode,
                    vision_score=vision_score,
                    rul_cycles=rul_cycles,
                )
                return self.reply(rep.to_dict())

            if self.path == "/plan" and self.headers.get("X-Orion") == "plan":
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 64 * 1024:
                        return self.send_error(413)
                    payload = json.loads(self.rfile.read(size).decode("utf-8"))
                    if not isinstance(payload, dict):
                        return self.send_error(400)
                    query = str(payload.get("query", "")).strip()
                    if not query:
                        return self.send_error(400)
                    raw_vis = payload.get("vision_score")
                    raw_rul = payload.get("rul_cycles")
                    raw_ent = payload.get("uncertainty_entropy")
                    for raw in (raw_vis, raw_rul, raw_ent):
                        if isinstance(raw, bool):
                            return self.send_error(400)
                    vision_score = float(raw_vis) if raw_vis is not None else None
                    rul_cycles = float(raw_rul) if raw_rul is not None else None
                    ent = float(raw_ent) if raw_ent is not None else None
                    for val in (vision_score, rul_cycles, ent):
                        if val is not None and not math.isfinite(val):
                            return self.send_error(400)
                    if vision_score is not None and not (0.0 <= vision_score <= 1.0):
                        return self.send_error(400)
                    if rul_cycles is not None and rul_cycles < 0.0:
                        return self.send_error(400)
                    if ent is not None and ent < 0.0:
                        return self.send_error(400)
                except (ValueError, UnicodeDecodeError, TypeError):
                    return self.send_error(400)
                from orion.agents import IndustrialPlanningAgent

                _, corpus = _get_graphrag()
                try:
                    rep = IndustrialPlanningAgent(corpus.store).plan(
                        query=query,
                        vision_score=vision_score,
                        rul_cycles=rul_cycles,
                        uncertainty_entropy=ent,
                    )
                except ValueError:
                    return self.send_error(400)
                return self.reply(rep.to_dict())

            if self.path != "/inspect" or self.headers.get("X-Orion") != "inspect":
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8 * 1024**2:
                    return self.send_error(413)
                with Image.open(io.BytesIO(self.rfile.read(size)), formats=["JPEG", "PNG", "WEBP"]) as image:
                    if image.width * image.height > 16_000_000:
                        return self.send_error(413)
                    x = transform(image.convert("RGB")).unsqueeze(0)
            except (ValueError, OSError, Image.DecompressionBombError):
                return self.send_error(400)
            score = model(x).softmax(1)[0, 1].item()
            self.reply(dict(score=score, defective=score >= metrics["threshold"]))

    return Console


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    run = args.run or max((p.parent for p in Path("runs").glob("*/model.pt")
                           if (p.parent / "metrics.json").exists()), default=None)
    if not run:
        parser.error("Generate samples and train first: python -m orion.synth_data && python -m scripts.train")
    torch.set_num_threads(2)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(run)) as server:
        print(f"Serving {run} at http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()
