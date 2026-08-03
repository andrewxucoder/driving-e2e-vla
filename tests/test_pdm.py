import torch

from driving_e2e_vla.evaluation.pdm import pdm_score


def _straight(b=1, h=8):
    dx = torch.ones(b, h, 1)
    dy = torch.zeros(b, h, 1)
    return torch.cumsum(torch.cat([dx, dy], dim=-1), dim=1)


def test_clear_path_scores_high():
    pred = gt = _straight()
    agents = torch.zeros(1, 8, 4, 5)
    mask = torch.zeros(1, 8, 4)
    sc = pdm_score(pred, gt, agents, mask)
    assert sc["nc"].item() == 1.0 and sc["ttc"].item() == 1.0
    assert sc["ep"].item() == 1.0 and sc["comf"].item() == 1.0
    assert sc["pdm_proxy"].item() == 1.0


def test_agent_on_path_triggers_collision():
    pred = gt = _straight()
    agents = torch.zeros(1, 8, 1, 5)
    # agent box sitting on the ego path at step 4 (x≈5), size 2x2
    agents[0, 4, 0] = torch.tensor([5.0, 0.0, 2.0, 2.0, 0.0])
    mask = torch.zeros(1, 8, 1)
    mask[0, 4, 0] = 1.0
    sc = pdm_score(pred, gt, agents, mask)
    assert sc["nc"].item() == 0.0       # collision -> NC gate zero
    assert sc["pdm_proxy"].item() == 0.0     # NC multiplies the whole score


def test_progress_shortfall_lowers_ep():
    gt = _straight()                    # reaches x=8
    pred = _straight() * 0.4            # only 40% as far
    agents, mask = torch.zeros(1, 8, 1, 5), torch.zeros(1, 8, 1)
    sc = pdm_score(pred, gt, agents, mask)
    assert 0.3 < sc["ep"].item() < 0.5
    assert sc["pdm_proxy"].item() < 1.0
