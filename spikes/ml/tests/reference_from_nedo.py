#!/usr/bin/env python3
"""A reference for ml_test from the authors' own network (a checkout of github.com/zhojyu/nedo).

    reference_from_nedo.py <nedo checkout> <checkpoint.pt> reference.pt

One pass of nedo/nn/network.py on a random graph with random inputs: the update, the new scale, and the
parameters' gradients as its training normalises them. It loads two files of the checkout, network.py and state.py.
"""
import importlib.util, sys, types, torch
root, weights, out = sys.argv[1:4]
pkg = types.ModuleType("nedo"); pkg.__path__ = [root + "/nedo"]; sys.modules["nedo"] = pkg
nn = types.ModuleType("nedo.nn"); nn.__path__ = [root + "/nedo/nn"]; sys.modules["nedo.nn"] = nn
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
state = load("nedo.state", root + "/nedo/state.py"); net = load("nedo.nn.network", root + "/nedo/nn/network.py")
torch.manual_seed(0); n = 200
e = torch.randint(0, n, (2, 900)); e = e[:, e[0] != e[1]]; e = torch.unique(torch.cat((e, e.flip(0)), 1), dim=1)
pinned = torch.zeros(n, dtype=torch.bool); pinned[:17] = True
c = torch.load(weights, map_location="cpu", weights_only=True)
m = net.LearnedOptimizer(**c["config"]["network"]); m.load_state_dict(c["network"])
g = torch.randn(1, n, 3) * 37; h = state.History(torch.randn(1, n, 3) * 50, torch.randn(1, n, 3) * 2e-3, torch.log(torch.tensor([[[1e-3, 2e-3, 5e-4]]])))
u, h2 = m(gradient=g, history=h, pinned=pinned, graph=net.MeshGraph.build(e, n))
gx = torch.randn_like(g) * (~pinned)[None, :, None]
(u * gx).sum().backward()
d = dict(edges=e, pinned=pinned, gradient=g[0], last_gradient=h.last_gradient[0], last_update=h.last_update[0], log_scale=h.log_scale[0], update=u[0].detach(), new_log_scale=h2.log_scale[0].detach(), loss_gradient=gx[0])
for k, p in m.named_parameters(): d["grad." + k] = p.grad.clone()
torch.save(d, out); print("reference", u.abs().max().item())
