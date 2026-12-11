"""Local smoke test for TransformerAgentV2 — no OpenMM, pure torch, CPU.

Verifies:
  1. forward-pass shapes for act() / evaluate() / _encode()
  2. causality: perturbing a *future* padded timestep does NOT change the
     current-step action prediction
  3. variable-length (padding) handling is correct
  4. a BC-style gradient step runs and updates parameters
  5. drop-in compatibility: has _encode + mu_head, and log_std.fill_() works
     (the exact call train.py makes)
"""
import numpy as np
import torch

from agents import TransformerAgentV2, TransformerAgent

torch.manual_seed(0)
np.random.seed(0)

STATE_DIM, ACTION_DIM, MAXT = 6, 3, 20
agent = TransformerAgentV2(STATE_DIM, ACTION_DIM, max_seq_len=MAXT + 1)
n_params = sum(p.numel() for p in agent.parameters())
print(f"[v2] params = {n_params}")

B, T = 4, 8
h_s = torch.randn(B, T, STATE_DIM)
h_a = torch.randn(B, T, ACTION_DIM)
h_r = torch.randn(B, T, 1)
lengths = torch.tensor([8, 5, 3, 1], dtype=torch.long)

# ---- 1. shapes ----
enc = agent._encode(h_s, h_a, h_r, lengths)
assert enc.shape == (B, agent.d_model), enc.shape
a, logp, v = agent.act(h_s, h_a, h_r, lengths, training=False)
assert a.shape == (B, ACTION_DIM) and logp.shape == (B,) and v.shape == (B,), (a.shape, logp.shape, v.shape)
assert torch.all(a <= 1.0) and torch.all(a >= -1.0), "action out of box"
lp, val, ent = agent.evaluate(h_s, h_a, h_r, lengths, a)
assert lp.shape == (B,) and val.shape == (B,) and ent.shape == (B,), (lp.shape, val.shape, ent.shape)
print("[v2] 1. shapes OK")

# ---- 2. causality: perturb a token PAST the sequence length; prediction must not change ----
# For batch element 2, length=3, so timesteps >=3 are padded/future.
with torch.no_grad():
    mu_before, _, _ = agent.act(h_s, h_a, h_r, lengths, training=False)
    h_s2 = h_s.clone()
    h_s2[2, 5] += 100.0   # blow up a state at t=5 (>= length 3 -> should be ignored)
    mu_after, _, _ = agent.act(h_s2, h_a, h_r, lengths, training=False)
    delta = (mu_before[2] - mu_after[2]).abs().max().item()
    assert delta < 1e-5, f"causality/padding violated: delta={delta}"
    # sanity: perturbing WITHIN length DOES change prediction
    h_s3 = h_s.clone(); h_s3[2, 1] += 100.0
    mu_within, _, _ = agent.act(h_s3, h_a, h_r, lengths, training=False)
    delta_in = (mu_before[2] - mu_within[2]).abs().max().item()
    assert delta_in > 1e-4, f"within-length perturbation had no effect: {delta_in}"
print(f"[v2] 2. causality OK (future delta={delta:.2e}, within-length delta={delta_in:.2e})")

# ---- 3. length-1 edge case ----
enc1 = agent._encode(h_s[:1], h_a[:1], h_r[:1], torch.tensor([1]))
assert enc1.shape == (1, agent.d_model)
assert torch.isfinite(enc1).all(), "NaN/inf at length-1"
print("[v2] 3. length-1 edge case OK")

# ---- 4. BC gradient step ----
opt = torch.optim.Adam(agent.parameters(), lr=1e-3)
target = torch.randn(B, ACTION_DIM).clamp(-1, 1)
p0 = agent.mu_head.weight.detach().clone()
for _ in range(5):
    h = agent._encode(h_s, h_a, h_r, lengths)
    mu = torch.tanh(agent.mu_head(h))
    loss = ((mu - target) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
moved = (agent.mu_head.weight.detach() - p0).abs().max().item()
assert moved > 0, "params did not update"
assert torch.isfinite(loss), "loss went NaN"
print(f"[v2] 4. BC grad step OK (final loss={loss.item():.4f}, mu_head moved={moved:.3e})")

# ---- 5. drop-in compatibility with train.py ----
assert hasattr(agent, "_encode") and hasattr(agent, "mu_head")
with torch.no_grad():
    agent.log_std.fill_(-1.5)   # exact call train.py makes after BC (wrapped in no_grad)
assert torch.allclose(agent.log_std, torch.full((ACTION_DIM,), -1.5))
# agent_mu-style extraction
h = agent._encode(h_s, h_a, h_r, lengths)
mu = torch.tanh(agent.mu_head(h))
assert mu.shape == (B, ACTION_DIM)
print("[v2] 5. drop-in compat (log_std.fill_, _encode+mu_head) OK")

# ---- param-count comparison vs v1 ----
v1 = TransformerAgent(STATE_DIM, ACTION_DIM, max_seq_len=MAXT + 1)
print(f"\n[compare] v1 params = {sum(p.numel() for p in v1.parameters())}"
      f"   v2 params = {n_params}")
print("\nALL TESTS PASSED")
