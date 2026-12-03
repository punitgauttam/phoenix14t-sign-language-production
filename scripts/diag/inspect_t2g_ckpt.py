"""Read-only inspection of a Text2Gloss last.pt (loads with map_location=cpu; never writes)."""
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
s = ck["state"]; r = ck["rng"]
print("state: step", s["step"], "epoch", s["epoch"], "best", s["best_dev_bleu4"], "@", s["best_step"],
      "n_hist", len(s["history"]), "has_data_rng", "data_rng" in s)
print("rng.torch", type(r["torch"]).__name__, r["torch"].dtype, r["torch"].device, tuple(r["torch"].shape))
print("rng.cuda", None if r["cuda"] is None else [(t.dtype, t.device.type, tuple(t.shape)) for t in r["cuda"]])
print("rng.py version", r["py"][0])
o = ck["opt"]; st = next(iter(o["state"].values()))
print("opt lr", o["param_groups"][0]["lr"], "adam step", float(st["step"]), "n_param_states", len(o["state"]))
assert r["torch"].dtype == torch.uint8 and int(float(st["step"])) == s["step"], "inconsistent checkpoint"
torch.set_rng_state(r["torch"].cpu()); print("cpu rng restore OK")
if torch.cuda.is_available() and r["cuda"] is not None:
    torch.cuda.set_rng_state_all([t.cpu() for t in r["cuda"]])
    assert torch.equal(torch.cuda.get_rng_state(0), r["cuda"][0]); print("cuda rng restore OK")
print("CHECK_OK")
