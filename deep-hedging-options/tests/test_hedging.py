import math

import torch

from src.hedging import (Config, DeepHedger, load_model, simulate_paths,
                         portfolio_engine, risk_metrics, evaluate)

C = Config(100.0, 100.0, 0.2, 30/365, 30, 0.001, 1.0, 2.287150628044969)


def test_simulation():
    paths = simulate_paths(C, 32, 0.2, seed=123)
    assert paths.shape == (32, 31)
    assert torch.all(paths > 0)
    assert torch.equal(paths, simulate_paths(C, 32, 0.2, seed=123))
    assert torch.all(simulate_paths(C, 32, 0.0) == 100)
    assert torch.allclose(simulate_paths(C, 32, 0.0, 0.15)[:, -1], torch.full((32,), 115.0))


def test_portfolio():
    paths = torch.tensor([[100., 110., 105.]])
    positions = torch.tensor([[0.5, 0.75]])
    pnl, costs = portfolio_engine(paths, positions, C, 0.001)
    assert torch.allclose(costs, torch.tensor([0.15625]))
    assert torch.allclose(pnl, torch.tensor([C.premium - 5 + 1.25 - 0.15625]))
    pnl, costs = portfolio_engine(paths, torch.zeros_like(positions), C, 0.001)
    assert torch.all(costs == 0)
    assert torch.allclose(pnl, torch.tensor([C.premium - 5]))


def test_risk():
    pnl = -torch.arange(1, 101, dtype=torch.float64)
    metrics = risk_metrics(pnl, torch.zeros_like(pnl), 1.0)
    assert math.isclose(metrics['ES 95'], 98.0)
    assert metrics['ES 95'] >= metrics['VaR 95']
    constant = torch.full((32,), -2.0)
    assert math.isclose(risk_metrics(constant, torch.zeros_like(constant), 1.0)['Entropic Risk'], 2.0)


def test_checkpoint_and_evaluation(tmp_path):
    torch.manual_seed(42)
    original = DeepHedger(C)
    path = tmp_path / 'test.pt'
    torch.save({'config': vars(C), 'model_state_dict': original.state_dict()}, path)
    model, config = load_model(path)
    assert config == C
    paths = simulate_paths(C, 64, 0.2)
    assert torch.allclose(model(paths), original(paths))
    frame, results = evaluate(paths, model, C, C.cost_rate)
    assert len(frame) == 5
    positions = results['Deep Hedging']['positions']
    assert positions.shape == (64, 30)
    assert torch.all((positions >= 0) & (positions <= 1))
    assert torch.isfinite(positions).all()
    modified = paths.clone()
    modified[:, 11:] *= 1.2
    assert torch.allclose(positions[:, :11], model(modified)[:, :11])
    assert all(torch.isfinite(r['pnl']).all() for r in results.values())
    assert all(torch.all(r['costs'] >= 0) for r in results.values())
