"""Exercise a local-only console with a deterministic, disposable checkpoint."""
import json
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

import torch

from orion.model import build_model
from scripts.console import STATIC, handler


def test_inspection(tmp_path):
    config = {"dataset": {"image_size": 64, "category": "synthetic_widget"},
              "model": {"name": "small_cnn"}, "train": {"seed": 42}}
    (tmp_path / "config.yaml").write_text(json.dumps(config))
    (tmp_path / "metrics.json").write_text('{"threshold":0.4}')
    model = build_model("small_cnn", num_classes=2, pretrained=False)
    for p in model.parameters():
        p.data.zero_()
    torch.save(model.state_dict(), tmp_path / "model.pt")
    with ThreadingHTTPServer(("127.0.0.1", 0), handler(tmp_path)) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            client = HTTPConnection(*server.server_address, timeout=30)
            client.request("GET", "/model")
            assert json.loads(client.getresponse().read())["name"] == "small_cnn"
            headers = {"X-Orion": "inspect"}
            client.request("POST", "/inspect", (STATIC / "scratch.png").read_bytes(), headers)
            assert json.loads(client.getresponse().read()) == {"score": 0.5, "defective": True}
            client.request("POST", "/inspect", b"invalid", headers)
            assert client.getresponse().status == 400
            client.close()
        finally:
            server.shutdown()
            thread.join()
