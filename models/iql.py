import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import config

def create_mlp(input_dim, hidden_dims, output_dim=None, output_activation=None, dropout=0.0):
    layers = []
    prev = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    if output_dim is not None:
        layers.append(nn.Linear(prev, output_dim))
        if output_activation is not None:
            layers.append(output_activation())
    return nn.Sequential(*layers)


class Squeeze(nn.Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim
    def forward(self, x):
        return x.squeeze(self.dim)


class GaussianPolicy(nn.Module):
    """Continuous-only — no tanh, no max_action. Deliberately deviating from the reference
    HybridPolicy here: we're trusting IQL's own state-conditioned conservatism (per the
    earlier decision) rather than a hard architectural clamp."""
    def __init__(self, state_dim, action_dim, hidden_dim, n_hidden, dropout, log_std_min, log_std_max):
        super().__init__()
        self.mean_net = create_mlp(state_dim, [hidden_dim] * n_hidden, output_dim=action_dim, dropout=dropout)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.log_std_min, self.log_std_max = log_std_min, log_std_max

    def forward(self, state):
        mean = self.mean_net(state)
        std = torch.exp(self.log_std.clamp(self.log_std_min, self.log_std_max))
        return torch.distributions.Normal(mean, std)

    @torch.no_grad()
    def get_action(self, state, deterministic=True):
        dist = self(state)
        return dist.mean if deterministic else dist.sample()

class ZeroInflatedGaussianPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, n_hidden, dropout, log_std_min, log_std_max, zero_eps=1e-3):
        super().__init__()
        self.trunk = create_mlp(state_dim, [hidden_dim]*n_hidden, dropout=dropout)
        self.mean_head = nn.Linear(hidden_dim, action_dim)   # predicts mean of log(action)
        self.zero_gate_head = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.log_std_min, self.log_std_max = log_std_min, log_std_max
        self.zero_eps = zero_eps

    def _params(self, state):
        h = self.trunk(state)
        mean = self.mean_head(h)
        zero_logit = self.zero_gate_head(h)
        std = torch.exp(self.log_std.clamp(self.log_std_min, self.log_std_max))
        return mean, std, zero_logit

    def log_prob(self, state, action):
        mean, std, zero_logit = self._params(state)
        is_zero = (action.abs() < self.zero_eps).float()
        p_zero = torch.sigmoid(zero_logit)
        safe_action = action.clamp_min(self.zero_eps)
        log_action = torch.log(safe_action)
        lognormal_lp = torch.distributions.Normal(mean, std).log_prob(log_action) - log_action  # Jacobian term, same as BehaviorDensity
        lp = is_zero * torch.log(p_zero.clamp_min(1e-6)) + \
             (1 - is_zero) * (torch.log((1 - p_zero).clamp_min(1e-6)) + lognormal_lp)
        return lp

    @torch.no_grad()
    def get_action(self, state, deterministic=True, return_gate=False):
        mean, std, zero_logit = self._params(state)
        p_zero = torch.sigmoid(zero_logit)
        withhold = (p_zero > 0.5) if deterministic else torch.bernoulli(p_zero).bool()

        continuous_action = torch.exp(mean) if deterministic \
                             else torch.exp(torch.distributions.Normal(mean, std).sample())
        action = torch.where(withhold, torch.zeros_like(mean), continuous_action)

        if return_gate:
            return action, ~withhold
        return action

class MixtureDensityPolicy(nn.Module):
    """No explicit zero-gate — one component absorbs the zero-spike as an emergent
    property (Bishop, 1994). get_action mode-follows: picks the highest-weight
    component's own mean, per dimension — validated tonight as essentially free
    (max component weight ~0.996-1.0, weighted-mean and mode differ by <0.01)."""
    def __init__(self, state_dim, action_dim, hidden_dim, n_hidden, dropout=0.0,
                 n_components=3, log_var_min=-2.0, log_var_max=2.0):
        super().__init__()
        self.action_dim, self.n_components = action_dim, n_components
        self.log_var_min, self.log_var_max = log_var_min, log_var_max
        self.trunk = create_mlp(state_dim, [hidden_dim]*n_hidden, dropout=dropout)
        self.pi_head = nn.Linear(hidden_dim, action_dim * n_components)
        self.mu_head = nn.Linear(hidden_dim, action_dim * n_components)
        self.log_var_head = nn.Linear(hidden_dim, action_dim * n_components)

    def _params(self, state):
        h = self.trunk(state)
        B = state.shape[0]
        pi = torch.softmax(self.pi_head(h).view(B, self.action_dim, self.n_components), dim=-1)
        mu = self.mu_head(h).view(B, self.action_dim, self.n_components)
        log_var = self.log_var_head(h).view(B, self.action_dim, self.n_components).clamp(self.log_var_min, self.log_var_max)
        return pi, mu, torch.exp(0.5 * log_var), log_var

    def log_prob(self, state, action):
        pi, mu, std, log_var = self._params(state)
        component_lp = torch.distributions.Normal(mu, std).log_prob(action.unsqueeze(-1))
        lp = torch.logsumexp(torch.log(pi.clamp_min(1e-8)) + component_lp, dim=-1)
        return lp, log_var

    @torch.no_grad()
    def get_action(self, state, deterministic=True, return_gate=False):
        pi, mu, std, log_var = self._params(state)
        top_k = pi.argmax(-1, keepdim=True)
        mode_mean = mu.gather(-1, top_k).squeeze(-1)
        mode_std  = std.gather(-1, top_k).squeeze(-1)
        action = mode_mean if deterministic else torch.distributions.Normal(mode_mean, mode_std).sample()

        if return_gate:
            # HEURISTIC, not exact: approximates "administered" as "the selected component
            # isn't the one sitting nearest zero." Unlike the old sigmoid gate, there's no
            # crisp probability here — validate this against real treatment_mask on val
            # data before trusting it for the world-model rollout feature.
            zero_component = mu.abs().argmin(-1, keepdim=True)
            return action, ~(top_k == zero_component).squeeze(-1)
        return action

class TwinQ(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, n_hidden, dropout):
        super().__init__()
        dims = [hidden_dim] * n_hidden
        self.q1 = nn.Sequential(create_mlp(state_dim + action_dim, dims, output_dim=1, dropout=dropout), Squeeze(-1))
        self.q2 = nn.Sequential(create_mlp(state_dim + action_dim, dims, output_dim=1, dropout=dropout), Squeeze(-1))

    def both(self, state, action):
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)

    def forward(self, state, action):
        q1, q2 = self.both(state, action)
        return torch.min(q1, q2)


class ValueFunction(nn.Module):
    def __init__(self, state_dim, hidden_dim, n_hidden, dropout):
        super().__init__()
        self.v = nn.Sequential(create_mlp(state_dim, [hidden_dim] * n_hidden, output_dim=1, dropout=dropout), Squeeze(-1))

    def forward(self, state):
        return self.v(state)


def asymmetric_l2_loss(u, tau):
    return torch.mean(torch.abs(tau - (u < 0).float()) * u ** 2)


def soft_update(target, source, tau):
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.copy_(tp.data * (1.0 - tau) + sp.data * tau)


class ImplicitQLearning:
    def __init__(self, encoder, actor, qf, vf,
                 encoder_optimizer, actor_optimizer, qf_optimizer, vf_optimizer,
                 iql_tau, beta, discount, target_tau, exp_adv_max, encoder_grad_clip,   # NEW param
                 use_context_mask, use_treatment_mask, use_delta_t, use_pat_summary, device):
        self.encoder = encoder
        self.actor, self.qf, self.vf = actor, qf, vf
        self.q_target = copy.deepcopy(qf).requires_grad_(False).to(device)

        self.encoder_optimizer = encoder_optimizer
        self.actor_optimizer, self.qf_optimizer, self.vf_optimizer = actor_optimizer, qf_optimizer, vf_optimizer

        self.iql_tau, self.beta, self.discount = iql_tau, beta, discount
        self.target_tau, self.exp_adv_max = target_tau, exp_adv_max
        self.encoder_grad_clip = encoder_grad_clip   # NEW
        self.use_context_mask, self.use_treatment_mask = use_context_mask, use_treatment_mask
        self.use_delta_t, self.use_pat_summary = use_delta_t, use_pat_summary
        self.device = device

    def _encode(self, batch, prefix, track_grad):
        pat_summary_key = f'{prefix}pat_summary'
        kwargs = dict(
            measurements=batch[f'{prefix}measurements'].to(self.device),
            treatments=batch[f'{prefix}treatments'].to(self.device),
            datetime=batch[f'{prefix}datetime'].to(self.device),
            demographics=batch['demographics'].to(self.device),
            context_mask=batch[f'{prefix}context_mask'].to(self.device) if self.use_context_mask else None,
            treatment_mask=batch[f'{prefix}treatment_mask'].to(self.device) if self.use_treatment_mask else None,
            delta_t=batch[f'{prefix}delta_t'].to(self.device) if self.use_delta_t else None,
            pat_summary=(batch[pat_summary_key].to(self.device)
                         if self.use_pat_summary and pat_summary_key in batch else None),
        )
        if track_grad:
            return self.encoder.encode(**kwargs)
        with torch.no_grad():
            return self.encoder.encode(**kwargs)

    def learn(self, batch):
        log_dict = {}
        self.encoder_optimizer.zero_grad()

        state = self._encode(batch, prefix='', track_grad=True)
        with torch.no_grad():
            next_state = self._encode(batch, prefix='next_', track_grad=False)
            next_v = self.vf(next_state)

        action = batch['action'].to(self.device)
        reward = batch['reward'].to(self.device)
        done   = batch['done'].to(self.device)

        adv = self._update_v(state, action, log_dict, retain_graph=True)
        self._update_q(state, action, reward, done, next_v, log_dict, retain_graph=True)
        self._update_policy(state, action, adv, log_dict, retain_graph=False)

        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), self.encoder_grad_clip)  # NEW
        self.encoder_optimizer.step()
        return log_dict

    def _update_v(self, state, action, log_dict, retain_graph):
        with torch.no_grad():
            target_q = self.q_target(state, action)
        v = self.vf(state)
        adv = target_q - v
        v_loss = asymmetric_l2_loss(adv, self.iql_tau)
        log_dict['value_loss'], log_dict['v'] = v_loss.item(), v.mean().item()

        self.vf_optimizer.zero_grad()
        v_loss.backward(retain_graph=retain_graph)
        self.vf_optimizer.step()
        return adv.detach()

    def _update_q(self, state, action, reward, done, next_v, log_dict, retain_graph):
        targets = reward + (1.0 - done) * self.discount * next_v
        q1, q2 = self.qf.both(state, action)
        q_loss = (F.mse_loss(q1, targets) + F.mse_loss(q2, targets)) / 2
        log_dict['q_loss'], log_dict['q'] = q_loss.item(), q1.mean().item()

        self.qf_optimizer.zero_grad()
        q_loss.backward(retain_graph=retain_graph)
        self.qf_optimizer.step()
        soft_update(self.q_target, self.qf, self.target_tau)

    def _update_policy(self, state, action, adv, log_dict, retain_graph):
        exp_adv = torch.exp(self.beta * adv).clamp(max=self.exp_adv_max)
        lp, log_var = self.actor.log_prob(state, action)
        bc_loss = -lp.sum(-1)
        policy_loss = torch.mean(exp_adv * bc_loss) + config.IQL_ACTOR_VAR_REG * (log_var ** 2).mean()
        log_dict['actor_loss'] = policy_loss.item()

        self.actor_optimizer.zero_grad()
        policy_loss.backward(retain_graph=retain_graph)
        self.actor_optimizer.step()

    def learn_mixed(self, real_batch, synthetic_batch):
        log_dict = {}
        with torch.no_grad():
            real_state = self._encode(real_batch, prefix='', track_grad=False)
            real_next_state = self._encode(real_batch, prefix='next_', track_grad=False)

        synth_state = synthetic_batch['state'].to(self.device)
        synth_next_state = synthetic_batch['next_state'].to(self.device)

        state = torch.cat([real_state, synth_state], dim=0)
        next_state = torch.cat([real_next_state, synth_next_state], dim=0)
        action = torch.cat([real_batch['action'].to(self.device), synthetic_batch['action'].to(self.device)], dim=0)
        reward = torch.cat([real_batch['reward'].to(self.device), synthetic_batch['reward'].to(self.device)], dim=0)
        done   = torch.cat([real_batch['done'].to(self.device), synthetic_batch['done'].to(self.device)], dim=0)

        with torch.no_grad():
            next_v = self.vf(next_state)

        adv = self._update_v(state, action, log_dict, retain_graph=False)
        self._update_q(state, action, reward, done, next_v, log_dict, retain_graph=False)
        self._update_policy(state, action, adv, log_dict, retain_graph=False)
        return log_dict

#Classes used in evaluation
class BehaviorDensity(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, n_hidden, zero_eps=1e-3):
        super().__init__()
        self.trunk = create_mlp(state_dim, [hidden_dim]*n_hidden)
        self.mean_head = nn.Linear(hidden_dim, action_dim)   # predicts mean of log(action)
        self.zero_gate_head = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.log_var_min = -math.log(2 * math.pi)
        self.log_var_max = 2.0
        self.zero_eps = zero_eps

    def _params(self, state):
        h = self.trunk(state)
        mean = self.mean_head(h)
        zero_logit = self.zero_gate_head(h)
        log_var = torch.clamp(2 * self.log_std, self.log_var_min, self.log_var_max)
        std = torch.exp(0.5 * log_var)
        return mean, std, zero_logit, log_var

    def log_prob(self, state, action):
        mean, std, zero_logit, log_var = self._params(state)
        is_zero = (action.abs() < self.zero_eps).float()
        p_zero = torch.sigmoid(zero_logit)
        safe_action = action.clamp_min(self.zero_eps)
        log_action = torch.log(safe_action)
        lognormal_lp = torch.distributions.Normal(mean, std).log_prob(log_action) - log_action  # Jacobian term
        lp = is_zero * torch.log(p_zero.clamp_min(1e-6)) + \
             (1 - is_zero) * (torch.log((1 - p_zero).clamp_min(1e-6)) + lognormal_lp)
        return lp, log_var

class MixtureDensityBehavior(nn.Module):
    """Validated tonight: K=3 components land coverage-std right at the theoretical
    floor for well-fit Gaussian-family data (~1.0-1.2 for 3 combined dimensions)."""
    def __init__(self, state_dim, action_dim, hidden_dim, n_hidden, n_components=3,
                 log_var_min=-2.0, log_var_max=2.0):
        super().__init__()
        self.action_dim, self.n_components = action_dim, n_components
        self.log_var_min, self.log_var_max = log_var_min, log_var_max
        self.trunk = create_mlp(state_dim, [hidden_dim]*n_hidden)
        self.pi_head = nn.Linear(hidden_dim, action_dim * n_components)
        self.mu_head = nn.Linear(hidden_dim, action_dim * n_components)
        self.log_var_head = nn.Linear(hidden_dim, action_dim * n_components)

    def _params(self, state):
        h = self.trunk(state)
        B = state.shape[0]
        pi = torch.softmax(self.pi_head(h).view(B, self.action_dim, self.n_components), dim=-1)
        mu = self.mu_head(h).view(B, self.action_dim, self.n_components)
        log_var = self.log_var_head(h).view(B, self.action_dim, self.n_components).clamp(self.log_var_min, self.log_var_max)
        return pi, mu, torch.exp(0.5 * log_var), log_var

    def log_prob(self, state, action):
        pi, mu, std, log_var = self._params(state)
        component_lp = torch.distributions.Normal(mu, std).log_prob(action.unsqueeze(-1))
        lp = torch.logsumexp(torch.log(pi.clamp_min(1e-8)) + component_lp, dim=-1)
        return lp, log_var

class FQECritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, n_hidden):
        super().__init__()
        self.q = create_mlp(state_dim + action_dim, [hidden_dim] * n_hidden, output_dim=1)
    def forward(self, state, action):
        return self.q(torch.cat([state, action], dim=-1)).squeeze(-1)