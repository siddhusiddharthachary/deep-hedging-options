"""Market simulation, saved hedge policy and portfolio risk accounting."""
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch import nn


@dataclass(frozen=True)
class Config:
    initial_price: float
    strike: float
    volatility: float
    maturity: float
    n_steps: int
    cost_rate: float
    risk_aversion: float
    premium: float

    @property
    def dt(self):
        return self.maturity / self.n_steps


class DeepHedger(nn.Module):
    """Same architecture and input scaling as the Phase 5 checkpoint."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.network = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(),
            nn.Linear(32, 1), nn.Sigmoid(),
        )

    def forward(self, paths):
        c = self.config
        previous = torch.zeros_like(paths[:, 0])
        positions = []
        for t in range(c.n_steps):
            tau = (c.n_steps - t) * c.dt
            moneyness = torch.log(paths[:, t] / c.strike) / (
                c.volatility * math.sqrt(tau)
            )
            features = torch.stack([
                moneyness,
                torch.full_like(previous, tau / c.maturity),
                previous,
            ], dim=1)
            previous = self.network(features).squeeze(-1)
            positions.append(previous)
        return torch.stack(positions, dim=1)


def load_model(path):
    """Load the user's own Phase 5 checkpoint, not an arbitrary external file."""
    path = Path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    c = Config(**checkpoint["config"])
    if (not all(math.isfinite(v) for v in vars(c).values())
            or min(c.initial_price, c.strike, c.volatility, c.maturity,
                   c.n_steps, c.risk_aversion) <= 0
            or c.cost_rate < 0 or c.premium < 0
            or not isinstance(c.n_steps, int)):
        raise ValueError("Invalid checkpoint configuration")
    model = DeepHedger(c)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().requires_grad_(False)
    return model, c


def simulate_paths(config, n_paths, sigma, jump=0.0, seed=700):
    """GBM with an optional single jump at a random interval on every path."""
    c = config
    if n_paths < 1 or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Invalid path count or volatility")
    if not math.isfinite(jump) or jump <= -1:
        raise ValueError("Jump must be greater than -100%")
    rng = torch.Generator().manual_seed(seed)
    shocks = torch.randn(n_paths, c.n_steps, generator=rng)
    log_returns = -0.5 * sigma**2 * c.dt + sigma * math.sqrt(c.dt) * shocks
    if jump != 0:
        jump_days = torch.randint(c.n_steps, (n_paths,), generator=rng)
        log_returns[torch.arange(n_paths), jump_days] += math.log1p(jump)
    log_prices = torch.cat([
        torch.zeros(n_paths, 1), log_returns.cumsum(dim=1)
    ], dim=1)
    return c.initial_price * log_prices.exp()


@torch.no_grad()
def generate_strategies(paths, model, config, threshold=0.1):
    """All policies retain the volatility assumption from training."""
    c = config
    remaining = torch.arange(c.n_steps, 0, -1, dtype=paths.dtype) * c.dt
    d1 = (torch.log(paths[:, :-1] / c.strike) + 0.5 * c.volatility**2 * remaining) / (
        c.volatility * remaining.sqrt()
    )
    delta = 0.5 * (1 + torch.erf(d1 / math.sqrt(2)))
    threshold_positions = delta.clone()
    for t in range(1, c.n_steps):
        prev = threshold_positions[:, t - 1]
        target = delta[:, t]
        threshold_positions[:, t] = torch.where(
            (target - prev).abs() >= threshold, target, prev
        )
    return {
        "No Hedge": torch.zeros_like(delta),
        "Static Hedge": delta[:, :1].expand_as(delta),
        "Daily Delta": delta,
        "Threshold Delta": threshold_positions,
        "Deep Hedging": model(paths),
    }


def portfolio_engine(paths, positions, config, cost_rate):
    """Cash-settled short call, zero interest, full hedge liquidation."""
    if paths.ndim != 2 or positions.shape != (paths.shape[0], paths.shape[1] - 1):
        raise ValueError("Invalid price or position dimensions")
    if not math.isfinite(cost_rate) or cost_rate < 0:
        raise ValueError("Invalid transaction cost rate")
    payoff = (paths[:, -1] - config.strike).clamp_min(0)
    gains = (positions * paths.diff(dim=1)).sum(dim=1)
    zero = torch.zeros_like(positions[:, :1])
    trades = torch.cat([zero, positions, zero], dim=1).diff(dim=1)
    costs = cost_rate * (trades.abs() * paths).sum(dim=1)
    pnl = config.premium - payoff + gains - costs
    return pnl, costs


def risk_metrics(pnl, costs, risk_aversion):
    pnl, costs = pnl.double(), costs.double()
    if pnl.numel() == 0 or not torch.isfinite(pnl).all() or not torch.isfinite(costs).all():
        raise ValueError("Empty or non-finite portfolio outcomes")
    losses = -pnl
    tail_count = max(1, (losses.numel() + 19) // 20)
    return {
        "Mean P&L": pnl.mean().item(),
        "Std Dev": pnl.std(unbiased=False).item(),
        "Loss Probability (%)": (pnl < 0).double().mean().item() * 100,
        "VaR 95": torch.quantile(losses, 0.95).item(),
        "ES 95": torch.topk(losses, tail_count).values.mean().item(),
        "Maximum Loss": losses.max().item(),
        "Entropic Risk": ((torch.logsumexp(-risk_aversion * pnl, dim=0)
                           - math.log(pnl.numel())) / risk_aversion).item(),
        "Average Cost": costs.mean().item(),
    }


@torch.no_grad()
def evaluate(paths, model, config, cost_rate, threshold=0.1):
    strategies = generate_strategies(paths, model, config, threshold)
    rows, outcomes = [], {}
    for name, positions in strategies.items():
        pnl, costs = portfolio_engine(paths, positions, config, cost_rate)
        rows.append({"Strategy": name, **risk_metrics(pnl, costs, config.risk_aversion)})
        outcomes[name] = {"positions": positions, "pnl": pnl, "costs": costs}
    return pd.DataFrame(rows), outcomes
