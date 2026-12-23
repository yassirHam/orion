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

            # Graph RAG + KG endpoints
            client.request("GET", "/kg/stats")
            kg_stats = json.loads(client.getresponse().read())
            assert kg_stats["num_nodes"] == 224 and kg_stats["num_edges"] == 1338

            diag_headers = {"X-Orion": "diagnose", "Content-Type": "application/json"}
            body = json.dumps({
                "query": "T30 HPC Outlet Temperature rise on turbofan blades",
                "vision_score": 0.92,
                "rul_cycles": 28.0,
            }).encode("utf-8")
            client.request("POST", "/diagnose", body, diag_headers)
            diag = json.loads(client.getresponse().read())
            assert diag["predicted_fault_mode"] == "fault_hpc_degradation"
            assert diag["recommended_procedure"] == "proc_borescope_wash"
            assert len(diag["causal_paths"]) >= 1

            client.request("POST", "/diagnose", b'{"query": ""}', diag_headers)
            assert client.getresponse().status == 400
            client.request("POST", "/diagnose", b"[]", diag_headers)
            assert client.getresponse().status == 400
            client.request("POST", "/diagnose", b'{"query": "hpc", "vision_score": "bad"}', diag_headers)
            assert client.getresponse().status == 400
            client.request("POST", "/diagnose", b'{"query": "hpc", "vision_score": "NaN"}', diag_headers)
            assert client.getresponse().status == 400

            plan_headers = {"X-Orion": "plan", "Content-Type": "application/json"}
            client.request("POST", "/plan", body, plan_headers)
            plan = json.loads(client.getresponse().read())
            assert plan["urgency_level"] == "CRITICAL"
            assert plan["escalated_to_human"] is True
            assert len(plan["trace"]) >= 3
            client.request("POST", "/plan", b"[]", plan_headers)
            assert client.getresponse().status == 400
            client.close()
        finally:
            server.shutdown()
            thread.join()
