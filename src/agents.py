"""
Two policy/critic architectures for the comparison:

  MLPAgent          — Markovian baseline; sees only current state.
  TransformerAgent  — Consumes the full in-episode history
                      [(s_0, a_0, r_0), ..., (s_{t-1}, a_{t-1}, r_{t-1}), (s_t, *, *)]
                      via a small causal Transformer.

Both expose the same API: act(history) -> (action, log_prob, value)
and evaluate(history, action) -> (log_prob, value, entropy).

Continuous diagonal-Gaussian policy in the normalized action box [-1, 1]^4.
The Env layer takes care of mapping [-1, 1] -> the real action bounds.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- shared helpers ----

def gaussian_log_prob(action, mu, log_std):
    var = (2.0 * log_std).exp()
    return (-0.5 * ((action - mu) ** 2 / var + 2.0 * log_std + math.log(2 * math.pi))).sum(dim=-1)


def gaussian_entropy(log_std):
    return (log_std + 0.5 * math.log(2 * math.pi * math.e)).sum(dim=-1)


# ============================================================
# MLP baseline (Markovian, no history)
# ============================================================
class MLPAgent(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=128, log_std_init=0.0):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.mu_head    = nn.Linear(hidden, action_dim)
        self.value_head = nn.Linear(hidden, 1)
        self.log_std    = nn.Parameter(torch.ones(action_dim) * log_std_init)
        self.action_dim = action_dim

    def _forward_last_state(self, history_states, history_actions, history_rewards, lengths):
        """history_states: (B, T, state_dim). We only use the LAST state."""
        idx = (lengths - 1).clamp(min=0)
        last = history_states[torch.arange(history_states.size(0)), idx]      # (B, state_dim)
        h = self.shared(last)
        mu = torch.tanh(self.mu_head(h))                                       # in [-1, 1]
        log_std = self.log_std.clamp(-3.0, 1.0)
        value = self.value_head(h).squeeze(-1)
        return mu, log_std, value

    def act(self, history_states, history_actions, history_rewards, lengths, training=True):
        mu, log_std, value = self._forward_last_state(history_states, history_actions, history_rewards, lengths)
        if training:
            std = log_std.exp()
            eps = torch.randn_like(mu)
            action = (mu + std * eps).clamp(-1.0, 1.0)
        else:
            action = mu
        logp = gaussian_log_prob(action, mu, log_std.unsqueeze(0).expand_as(mu))
        return action, logp, value

    def evaluate(self, history_states, history_actions, history_rewards, lengths, actions):
        mu, log_std, value = self._forward_last_state(history_states, history_actions, history_rewards, lengths)
        log_std_b = log_std.unsqueeze(0).expand_as(mu)
        logp = gaussian_log_prob(actions, mu, log_std_b)
        ent  = gaussian_entropy(log_std_b)
        return logp, value, ent


# ============================================================
# Transformer agent (consumes full episode history)
# ============================================================
class TransformerAgent(nn.Module):
    def __init__(self, state_dim, action_dim, max_seq_len=32,
                 d_model=64, n_heads=4, n_layers=2, log_std_init=0.0):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        # Three projections to d_model: state, action, reward
        self.state_proj  = nn.Linear(state_dim, d_model)
        self.action_proj = nn.Linear(action_dim, d_model)
        self.reward_proj = nn.Linear(1, d_model)
        self.pos_embed   = nn.Embedding(max_seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.0, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.mu_head    = nn.Linear(d_model, action_dim)
        self.value_head = nn.Linear(d_model, 1)
        self.log_std    = nn.Parameter(torch.ones(action_dim) * log_std_init)
        self.action_dim = action_dim

    def _encode(self, history_states, history_actions, history_rewards, lengths):
        """
        Build per-token embeddings = state_proj(s_t) + action_proj(a_{t-1}) + reward_proj(r_{t-1}).
        For t=0 the previous action/reward are zero (no history yet).
        Returns last-token hidden (B, d_model).
        history_states:  (B, T, state_dim)
        history_actions: (B, T, action_dim)   — shifted: index t is a_{t-1} (zero for t=0)
        history_rewards: (B, T, 1)            — shifted: index t is r_{t-1}
        lengths:         (B,) actual sequence lengths
        """
        B, T, _ = history_states.shape
        x = (self.state_proj(history_states)
             + self.action_proj(history_actions)
             + self.reward_proj(history_rewards))
        pos = self.pos_embed(torch.arange(T, device=x.device)).unsqueeze(0).expand(B, -1, -1)
        x = x + pos
        # causal mask
        causal = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        # padding mask: True where padded (after lengths[i])
        ar = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        pad_mask = ar >= lengths.unsqueeze(1)
        h = self.encoder(x, mask=causal, src_key_padding_mask=pad_mask)        # (B, T, d_model)
        idx = (lengths - 1).clamp(min=0)
        last = h[torch.arange(B), idx]                                          # (B, d_model)
        return last

    def act(self, history_states, history_actions, history_rewards, lengths, training=True):
        h = self._encode(history_states, history_actions, history_rewards, lengths)
        mu = torch.tanh(self.mu_head(h))
        log_std = self.log_std.clamp(-3.0, 1.0)
        value = self.value_head(h).squeeze(-1)
        if training:
            std = log_std.exp()
            eps = torch.randn_like(mu)
            action = (mu + std * eps).clamp(-1.0, 1.0)
        else:
            action = mu
        log_std_b = log_std.unsqueeze(0).expand_as(mu)
        logp = gaussian_log_prob(action, mu, log_std_b)
        return action, logp, value

    def evaluate(self, history_states, history_actions, history_rewards, lengths, actions):
        h = self._encode(history_states, history_actions, history_rewards, lengths)
        mu = torch.tanh(self.mu_head(h))
        log_std = self.log_std.clamp(-3.0, 1.0)
        value = self.value_head(h).squeeze(-1)
        log_std_b = log_std.unsqueeze(0).expand_as(mu)
        logp = gaussian_log_prob(actions, mu, log_std_b)
        ent  = gaussian_entropy(log_std_b)
        return logp, value, ent


# ============================================================
# Transformer agent v2 — improved architecture
# ============================================================
# Four upgrades over TransformerAgent (all motivated by the metastability /
# rebound problem and the upcoming PPO fine-tune):
#
#   1. Per-modality tokens (Decision-Transformer style). Instead of summing
#      state+action+reward into ONE token per timestep (lossy), each timestep
#      emits THREE tokens in causal order [reward_{t-1}, action_{t-1}, state_t].
#      The action prediction is read off the state token, which can attend to
#      the reward/action that preceded it. Gives attention more to work with.
#
#   2. Pre-LayerNorm transformer (norm_first=True) + input & output LayerNorm.
#      Post-LN (the v1 default) trains less stably, especially with the tiny
#      BC datasets (~200 timesteps) we use. Pre-LN is a strict win here.
#
#   3. State-dependent log_std. v1's log_std is a single global vector; v2 adds
#      a small head so the policy can be more/less exploratory depending on
#      context (near vs far from target). Kept backward-compatible: the global
#      `log_std` Parameter is the baseline (so train.py's `log_std.fill_()`
#      still works) and the head starts at zero output.
#
#   4. Modality-type embeddings so the encoder can tell reward/action/state
#      tokens apart, on top of the shared per-timestep positional embedding.
#
# Public API (act / evaluate / _encode / mu_head / log_std) is identical to
# TransformerAgent, so it is a drop-in for train.py's agent_mu and the
# BC/DAgger/PPO loops.
class TransformerAgentV2(nn.Module):
    def __init__(self, state_dim, action_dim, max_seq_len=32,
                 d_model=96, n_heads=4, n_layers=3, log_std_init=0.0):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.action_dim = action_dim

        self.state_proj  = nn.Linear(state_dim, d_model)
        self.action_proj = nn.Linear(action_dim, d_model)
        self.reward_proj = nn.Linear(1, d_model)

        self.pos_embed      = nn.Embedding(max_seq_len, d_model)   # per-timestep
        self.modality_embed = nn.Embedding(3, d_model)             # 0=reward,1=action,2=state
        self.input_ln       = nn.LayerNorm(d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.0, batch_first=True, activation="gelu",
            norm_first=True,                                        # <-- pre-LN
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.out_ln  = nn.LayerNorm(d_model)

        self.mu_head    = nn.Linear(d_model, action_dim)
        self.value_head = nn.Linear(d_model, 1)

        # State-dependent log_std: effective = log_std (global baseline) + head(h).
        # Head initialised to zero output so it starts identical to a global std.
        self.log_std      = nn.Parameter(torch.ones(action_dim) * log_std_init)
        self.log_std_head = nn.Linear(d_model, action_dim)
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.zeros_(self.log_std_head.bias)

    def _encode(self, history_states, history_actions, history_rewards, lengths):
        """Interleave per-timestep tokens [r_{t-1}, a_{t-1}, s_t] into a 3T
        causal sequence; return the last state-token hidden (B, d_model)."""
        B, T, _ = history_states.shape
        d = self.d_model

        r_tok = self.reward_proj(history_rewards)   # (B,T,d)
        a_tok = self.action_proj(history_actions)   # (B,T,d)
        s_tok = self.state_proj(history_states)     # (B,T,d)

        # timestep positional embedding (shared across the 3 modality tokens)
        tpos = self.pos_embed(torch.arange(T, device=history_states.device))  # (T,d)
        r_tok = r_tok + tpos + self.modality_embed.weight[0]
        a_tok = a_tok + tpos + self.modality_embed.weight[1]
        s_tok = s_tok + tpos + self.modality_embed.weight[2]

        # interleave -> (B, 3T, d): block t = [r, a, s]
        x = torch.stack([r_tok, a_tok, s_tok], dim=2).reshape(B, 3 * T, d)
        x = self.input_ln(x)

        L = 3 * T
        causal = torch.triu(torch.ones(L, L, device=x.device), diagonal=1).bool()
        block_idx = (torch.arange(L, device=x.device) // 3)        # (L,)
        pad_mask = block_idx.unsqueeze(0) >= lengths.unsqueeze(1)   # (B,L)

        h = self.encoder(x, mask=causal, src_key_padding_mask=pad_mask)
        h = self.out_ln(h)

        # read the state token of the last real timestep: position 3*(len-1)+2
        last_pos = (3 * (lengths - 1) + 2).clamp(min=2)
        last = h[torch.arange(B, device=x.device), last_pos]
        return last

    def _log_std(self, h, mu):
        raw = self.log_std.unsqueeze(0) + self.log_std_head(h)      # (B, action_dim)
        return raw.clamp(-3.0, 1.0)

    def act(self, history_states, history_actions, history_rewards, lengths, training=True):
        h = self._encode(history_states, history_actions, history_rewards, lengths)
        mu = torch.tanh(self.mu_head(h))
        log_std_b = self._log_std(h, mu)
        value = self.value_head(h).squeeze(-1)
        if training:
            std = log_std_b.exp()
            action = (mu + std * torch.randn_like(mu)).clamp(-1.0, 1.0)
        else:
            action = mu
        logp = gaussian_log_prob(action, mu, log_std_b)
        return action, logp, value

    def evaluate(self, history_states, history_actions, history_rewards, lengths, actions):
        h = self._encode(history_states, history_actions, history_rewards, lengths)
        mu = torch.tanh(self.mu_head(h))
        log_std_b = self._log_std(h, mu)
        value = self.value_head(h).squeeze(-1)
        logp = gaussian_log_prob(actions, mu, log_std_b)
        ent  = gaussian_entropy(log_std_b)
        return logp, value, ent
