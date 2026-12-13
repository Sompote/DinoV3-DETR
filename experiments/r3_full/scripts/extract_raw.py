"""Write the RAW (non-EMA) model weights of a Lightning last.ckpt as {"model": state_dict} (read-only on the source)."""
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = {k[len("model."):]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}
torch.save({"model": sd, "epoch": ck.get("epoch"), "note": "raw weights from " + sys.argv[1]}, sys.argv[2])
print("saved", sys.argv[2], len(sd), "tensors, epoch", ck.get("epoch"))
