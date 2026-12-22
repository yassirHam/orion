"""Serve the local ORION inspection console using a trusted baseline run."""
import argparse
import io
import json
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
            else:
                super().do_GET()

        @torch.inference_mode()
        def do_POST(self):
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
