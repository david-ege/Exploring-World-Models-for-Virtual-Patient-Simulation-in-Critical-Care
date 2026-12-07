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


class MixtureDensityPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, n_hidden, dropout=0.0,
                 n_components=3, log_var_min=-2.0, log_var_max=2.0):
        super().__init__()
        self.action_dim, self.n_components = action_dim, n_components
        self.log_var_min, self.log_var_max = log_var_min, log_var_max

        self.trunk = create_mlp(state_dim, [hidden_dim] * n_hidden, dropout=dropout)
        self.gate_head = nn.Linear(hidden_dim, action_dim)
        self.pi_head = nn.Linear(hidden_dim, action_dim * n_components)
        self.mu_head = nn.Linear(hidden_dim, action_dim * n_components)
        self.log_var_head = nn.Linear(hidden_dim, action_dim * n_components)

    def _params(self, state):
        h = self.trunk(state)
        B = state.shape[0]

        gate_logit = self.gate_head(h)
        pi = torch.softmax(
            self.pi_head(h).view(B, self.action_dim, self.n_components), dim=-1
        )
        mu = self.mu_head(h).view(B, self.action_dim, self.n_components)
        log_var = self.log_var_head(h).view(
            B, self.action_dim, self.n_components
        ).clamp(self.log_var_min, self.log_var_max)

        return gate_logit, pi, mu, torch.exp(0.5 * log_var), log_var

    def log_prob(self, state, action, observed):
        gate_logit, pi, mu, std, log_var = self._params(state)

        gate_lp = (
            observed * F.logsigmoid(gate_logit)
            + (1.0 - observed) * F.logsigmoid(-gate_logit)
        )

        component_lp = torch.distributions.Normal(
            mu, std
        ).log_prob(action.unsqueeze(-1))

        mixture_lp = torch.logsumexp(
            torch.log(pi.clamp_min(1e-8)) + component_lp, dim=-1
        )

        lp = gate_lp + observed * mixture_lp

        return lp, log_var

    @torch.no_grad()
    def get_action(self, state, deterministic=True, return_gate=False):
        gate_logit, pi, mu, std, _ = self._params(state)

        p_administer = torch.sigmoid(gate_logit)

        if deterministic:
            administered = p_administer >= 0.5
        else:
            administered = torch.bernoulli(p_administer).bool()

        top_k = pi.argmax(-1, keepdim=True)
        mode_mean = mu.gather(-1, top_k).squeeze(-1)
        mode_std = std.gather(-1, top_k).squeeze(-1)

        if deterministic:
            continuous_action = mode_mean
        else:
            continuous_action = torch.distributions.Normal(
                mode_mean, mode_std
            ).sample()

        action = torch.where(
            administered,
            continuous_action,
            torch.zeros_like(continuous_action)
        )

        if return_gate:
            return action, administered.float()

        return action

class TwinQ(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, n_hidden, dropout):
        super().__init__()
        dims = [hidden_dim] * n_hidden
        q_input_dim = state_dim + 2 * action_dim   # action + observed mask
        self.q1 = nn.Sequential(create_mlp(q_input_dim, dims, output_dim=1, dropout=dropout), Squeeze(-1))
        self.q2 = nn.Sequential(create_mlp(q_input_dim, dims, output_dim=1, dropout=dropout), Squeeze(-1))

    def both(self, state, action, observed):
        sa = torch.cat([state, action, observed], dim=-1)
        return self.q1(sa), self.q2(sa)

    def forward(self, state, action, observed):
        q1, q2 = self.both(state, action, observed)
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
                 iql_tau, beta, discount, target_tau, exp_adv_max, encoder_grad_clip,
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
        observed = batch['observed'].to(self.device)
        reward = batch['reward'].to(self.device)
        done   = batch['done'].to(self.device)

        adv = self._update_v(state, action, observed, log_dict, retain_graph=True)
        self._update_q(state, action, observed, reward, done, next_v, log_dict, retain_graph=True)
        self._update_policy(state, action, observed, adv, log_dict, retain_graph=False)

        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), self.encoder_grad_clip)  # NEW
        self.encoder_optimizer.step()
        return log_dict

    def _update_v(self, state, action, observed, log_dict, retain_graph):
        with torch.no_grad():
            target_q = self.q_target(state, action, observed)
        v = self.vf(state)
        adv = target_q - v
        v_loss = asymmetric_l2_loss(adv, self.iql_tau)
        log_dict['value_loss'], log_dict['v'] = v_loss.item(), v.mean().item()

        self.vf_optimizer.zero_grad()
        v_loss.backward(retain_graph=retain_graph)
        self.vf_optimizer.step()
        return adv.detach()

    def _update_q(self, state, action, observed, reward, done, next_v, log_dict, retain_graph):
        targets = reward + (1.0 - done) * self.discount * next_v
        q1, q2 = self.qf.both(state, action, observed)
        q_loss = (F.mse_loss(q1, targets) + F.mse_loss(q2, targets)) / 2
        log_dict['q_loss'], log_dict['q'] = q_loss.item(), q1.mean().item()

        self.qf_optimizer.zero_grad()
        q_loss.backward(retain_graph=retain_graph)
        self.qf_optimizer.step()
        soft_update(self.q_target, self.qf, self.target_tau)

    def _update_policy(self, state, action, observed, adv, log_dict, retain_graph):
        exp_adv = torch.exp(self.beta * adv).clamp(max=self.exp_adv_max)
        lp, log_var = self.actor.log_prob(state, action, observed)
        bc_loss = -lp.sum(-1)
        policy_loss = torch.mean(exp_adv * bc_loss) + config.IQL_ACTOR_VAR_REG * (log_var ** 2).mean()
        log_dict['actor_loss'] = policy_loss.item()
        self.actor_optimizer.zero_grad()
        policy_loss.backward(retain_graph=retain_graph)
        self.actor_optimizer.step()

    def learn_mixed(self, real_batch, synthetic_batch=None, v_on_real_only=False, eval_targets=False, q_clip=None):
        log_dict = {}
        dev = self.device
        with torch.no_grad():
            real_state = self._encode(real_batch, prefix='', track_grad=False)
            real_next_state = self._encode(real_batch, prefix='next_', track_grad=False)
        n_real = real_state.shape[0]

        keys = ('action', 'observed', 'reward', 'done')
        if synthetic_batch is not None and synthetic_batch['state'].shape[0] > 0:
            state = torch.cat([real_state, synthetic_batch['state'].to(dev)], dim=0)
            next_state = torch.cat([real_next_state, synthetic_batch['next_state'].to(dev)], dim=0)
            action, observed, reward, done = (torch.cat([real_batch[k].to(dev), synthetic_batch[k].to(dev)], dim=0)
                                              for k in keys)
        else:
            state, next_state = real_state, real_next_state
            action, observed, reward, done = (real_batch[k].to(dev) for k in keys)
        has_synth = state.shape[0] > n_real

        # ---- everything that is a regression target, computed once, no gradient ----
        with torch.no_grad():
            if eval_targets:
                vf_was, qt_was = self.vf.training, self.q_target.training
                self.vf.eval(); self.q_target.eval()
            next_v = self.vf(next_state)
            v_before = self.vf(state)
            target_q = self.q_target(state, action, observed)
            if eval_targets:
                self.vf.train(vf_was); self.q_target.train(qt_was)
            adv = target_q - v_before
            targets = reward + (1.0 - done) * self.discount * next_v
            if q_clip is not None:
                log_dict['target_clip_frac'] = (targets.abs() > q_clip).float().mean().item()
                targets = targets.clamp(-q_clip, q_clip)

        # ---- V: expectile regression (optionally only on dataset actions -> IQL stays in-sample) ----
        sl = slice(0, n_real) if v_on_real_only else slice(None)
        v = self.vf(state[sl])
        v_loss = asymmetric_l2_loss(target_q[sl] - v, self.iql_tau)
        self.vf_optimizer.zero_grad(); v_loss.backward(); self.vf_optimizer.step()
        log_dict['value_loss'], log_dict['v'] = v_loss.item(), v.mean().item()

        # ---- Q: TD regression on real + synthetic ----
        q1, q2 = self.qf.both(state, action, observed)
        q_loss = (F.mse_loss(q1, targets) + F.mse_loss(q2, targets)) / 2
        self.qf_optimizer.zero_grad(); q_loss.backward(); self.qf_optimizer.step()
        soft_update(self.q_target, self.qf, self.target_tau)
        log_dict['q_loss'], log_dict['q'] = q_loss.item(), q1.mean().item()

        # ---- actor: AWR on the whole batch (synthetic advantages carry the world-model feedback) ----
        self._update_policy(state, action, observed, adv, log_dict, retain_graph=False)

        # ---- diagnostics: which half drives the targets? ----
        with torch.no_grad():
            R, S = slice(0, n_real), slice(n_real, None)
            log_dict['q_real'] = q1[R].mean().item()
            log_dict['v_next_real'] = next_v[R].mean().item()
            log_dict['tgt_real'] = targets[R].mean().item()
            log_dict['norm_next_real'] = next_state[R].norm(dim=-1).mean().item()
            if has_synth:
                log_dict['q_synth'] = q1[S].mean().item()
                log_dict['v_s_synth'] = v_before[S].mean().item()
                log_dict['v_next_synth'] = next_v[S].mean().item()
                log_dict['r_synth'] = reward[S].mean().item()
                log_dict['tgt_synth'] = targets[S].mean().item()
                log_dict['norm_s_synth'] = state[S].norm(dim=-1).mean().item()
                log_dict['norm_next_synth'] = next_state[S].norm(dim=-1).mean().item()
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
    def __init__(self, state_dim, action_dim, hidden_dim, n_hidden, n_components=3,
                 log_var_min=-2.0, log_var_max=2.0):
        super().__init__()
        self.action_dim, self.n_components = action_dim, n_components
        self.log_var_min, self.log_var_max = log_var_min, log_var_max

        self.trunk = create_mlp(state_dim, [hidden_dim] * n_hidden)
        self.gate_head = nn.Linear(hidden_dim, action_dim)
        self.pi_head = nn.Linear(hidden_dim, action_dim * n_components)
        self.mu_head = nn.Linear(hidden_dim, action_dim * n_components)
        self.log_var_head = nn.Linear(hidden_dim, action_dim * n_components)

    def _params(self, state):
        h = self.trunk(state)
        B = state.shape[0]

        gate_logit = self.gate_head(h)

        pi = torch.softmax(
            self.pi_head(h).view(B, self.action_dim, self.n_components),
            dim=-1
        )

        mu = self.mu_head(h).view(
            B, self.action_dim, self.n_components
        )

        log_var = self.log_var_head(h).view(
            B, self.action_dim, self.n_components
        ).clamp(self.log_var_min, self.log_var_max)

        std = torch.exp(0.5 * log_var)

        return gate_logit, pi, mu, std, log_var

    def log_prob(self, state, action, observed):
        gate_logit, pi, mu, std, log_var = self._params(state)

        gate_lp = (
            observed * F.logsigmoid(gate_logit)
            + (1.0 - observed) * F.logsigmoid(-gate_logit)
        )

        component_lp = torch.distributions.Normal(
            mu, std
        ).log_prob(action.unsqueeze(-1))

        mixture_lp = torch.logsumexp(
            torch.log(pi.clamp_min(1e-8)) + component_lp,
            dim=-1
        )

        lp = gate_lp + observed * mixture_lp

        return lp, log_var

#FQE - evaluate policies compared to actual clinicians behaviors. 

class BatchedMLP(nn.Module):
    """M independent MLPs evaluated in parallel (one batched matmul per layer). x: [M, B, din] -> [M, B, dout]."""
    def __init__(self, n_members, din, hidden_dim, n_hidden, dout):
        super().__init__()
        dims = [din] + [hidden_dim] * n_hidden + [dout]
        self.W, self.b = nn.ParameterList(), nn.ParameterList()
        for i, o in zip(dims[:-1], dims[1:]):
            bound = 1 / math.sqrt(i)
            self.W.append(nn.Parameter(torch.empty(n_members, i, o).uniform_(-bound, bound)))
            self.b.append(nn.Parameter(torch.empty(n_members, 1, o).uniform_(-bound, bound)))

    def forward(self, x):
        for j, (W, b) in enumerate(zip(self.W, self.b)):
            x = torch.baddbmm(b, x, W)
            if j < len(self.W) - 1:
                x = torch.relu(x)
        return x


class FQECritic(nn.Module):
    """Ensemble of distributional (quantile) FQE critics. Input: state, action AND the observed/gate mask.
    forward -> [M, B, n_atoms] quantiles; value -> [M, B] (mean over quantiles)."""
    def __init__(self, state_dim, action_dim, hidden_dim, n_hidden, n_members=3, n_atoms=10):
        super().__init__()
        self.n_members, self.n_atoms = n_members, n_atoms
        self.net = BatchedMLP(n_members, state_dim + 2 * action_dim, hidden_dim, n_hidden, n_atoms)
        self.register_buffer('taus', (torch.arange(n_atoms).float() + 0.5) / n_atoms)

    def forward(self, state, action, observed):
        x = torch.cat([state, action, observed], -1)
        if x.dim() == 2:                                   # same inputs for every member
            x = x.unsqueeze(0).expand(self.n_members, -1, -1)
        return self.net(x)

    @torch.no_grad()
    def value(self, state, action, observed, chunk=8192):
        out = [self.forward(state[i:i + chunk], action[i:i + chunk], observed[i:i + chunk]).mean(-1)
               for i in range(0, state.shape[0], chunk)]
        return torch.cat(out, 1)                           # [M, N]


@torch.no_grad()
def policy_actions(actor, states, chunk=16384):
    """Deterministic (action, administered-mask) of an actor for many states; forces eval mode (no dropout)."""
    actor.eval()
    acts, obs = [], []
    for i in range(0, states.shape[0], chunk):
        a, o = actor.get_action(states[i:i + chunk], deterministic=True, return_gate=True)
        acts.append(a); obs.append(o)
    return torch.cat(acts), torch.cat(obs)


def next_real_actions(actions, observed, done, pids):
    """Next-row action/mask of the same patient (for evaluating the clinician). Verifies the row order first."""
    assert done[-1].item() == 1, "last cache row is not terminal"
    cont = (done.cpu().numpy() == 0)
    assert (pids[1:][cont[:-1]] == pids[:-1][cont[:-1]]).all(), "cache row order != patient/time order"
    return torch.roll(actions, -1, 0), torch.roll(observed, -1, 0)


def quantile_huber_loss(cur, tgt, taus, kappa=1.0, target_reduce='sum'):
    """cur, tgt: [M, B, n_atoms]. Quantile-Huber as in IntelliLung's DistFQE; returns the sum over members.
    target_reduce='sum' (default) sums over target atoms (loss = n_atoms x the plain mean, as in the paper and
    IntelliLung); 'mean' divides that by n_atoms."""
    u = tgt.unsqueeze(3) - cur.unsqueeze(2)                                 # [M, B, n_target, n_current]
    w = (taus.view(1, 1, 1, -1) - (u < 0).float()).abs()
    hub = torch.where(u.abs() <= kappa, 0.5 * u ** 2, kappa * (u.abs() - 0.5 * kappa))
    red = (w * hub).sum(2) if target_reduce == 'sum' else (w * hub).mean(2)
    return red.mean((1, 2)).sum()


def train_fqe(critic, S, A, O, R, S2, NOTD, NA, NO, src, discount, steps=20000, batch=1280, lr=1e-4,
              target_tau=0.005, weight_decay=1e-5, grad_clip=1.0, eval_at=(), callback=None, log_every=5000,
              kappa=1.0, loss_reduce='sum'):
    """Trains all members of `critic` at once. Member m bootstraps with next actions NA[src[m]] / NO[src[m]]
    (NA, NO: [P, N, dim]; src: LongTensor [M]). Use P=1 / src=0 for a single policy, or index 0 = real
    clinician actions and 1..P = policies. callback(step, critic) is called at every step in eval_at.
    Every log_every steps it prints the mean per-member gradient norm and the fraction of members clipped."""
    dev = S.device
    target = copy.deepcopy(critic).requires_grad_(False)
    opt = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=weight_decay)
    N, M = S.shape[0], critic.n_members
    gstat, gcnt = torch.zeros(2, device=dev), 0                               # [sum grad-norm, sum clipped-fraction]
    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (M, batch), device=dev)                    # independent batch per member
        x = torch.cat([S[idx], A[idx], O[idx]], -1)
        with torch.no_grad():
            nxt = target.net(torch.cat([S2[idx], NA[src[:, None], idx], NO[src[:, None], idx]], -1))
            tgt = R[idx].unsqueeze(-1) + NOTD[idx].unsqueeze(-1) * discount * nxt
        loss = quantile_huber_loss(critic.net(x), tgt, critic.taus, kappa=kappa, target_reduce=loss_reduce)
        opt.zero_grad(); loss.backward()
        if grad_clip:                                                         # clip each member separately
            with torch.no_grad():
                gn = sum(p.grad.pow(2).flatten(1).sum(1) for p in critic.parameters() if p.grad is not None).sqrt()
                sc = (grad_clip / (gn + 1e-6)).clamp(max=1.0)
                for p in critic.parameters():
                    p.grad.mul_(sc.view(-1, *([1] * (p.grad.dim() - 1))))
                gstat += torch.stack([gn.mean(), (gn > grad_clip).float().mean()]); gcnt += 1
        opt.step()
        with torch.no_grad():
            for tp, sp in zip(target.parameters(), critic.parameters()):
                tp.mul_(1 - target_tau).add_(sp, alpha=target_tau)
        if log_every and step % log_every == 0:
            msg = f"  FQE step {step}/{steps}  loss/member={loss.item() / M:.4f}"
            if gcnt:
                g = (gstat / gcnt).tolist(); msg += f"  grad-norm={g[0]:.2f}  clipped={100 * g[1]:.0f}%"
                gstat.zero_(); gcnt = 0
            print(msg)
        if callback is not None and step in eval_at:
            callback(step, critic)
    return critic