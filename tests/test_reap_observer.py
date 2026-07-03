import torch

from stratum.moe import patch_moe_block_for_reap_observation, pop_reap_observations
from stratum.reap.observer import ReapStatsAccumulator


class TinyExpert(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, hidden):
        return hidden * self.scale


class TinyMoE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 3
        self.num_experts_per_tok = 2
        self.gate = torch.nn.Linear(2, 3, bias=False)
        self.experts = torch.nn.ModuleList([
            TinyExpert(1.0),
            TinyExpert(2.0),
            TinyExpert(3.0),
        ])

    def forward(self, hidden_states):
        return hidden_states


class TinyTupleRouter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(2, 2))
        self.top_k = 1

    def forward(self, hidden):
        logits = torch.nn.functional.linear(hidden, self.weight)
        scores, indices = torch.topk(torch.softmax(logits.float(), dim=-1), k=1, dim=-1)
        return logits, scores.to(logits.dtype), indices


class TinyFusedExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 2
        self.gate_up_proj = torch.nn.Parameter(torch.zeros(2, 4, 2))
        self.down_proj = torch.nn.Parameter(torch.zeros(2, 2, 2))
        self.act_fn = lambda x: x


class TinyFusedMoE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 2
        self.num_experts_per_tok = 1
        self.gate = TinyTupleRouter()
        self.experts = TinyFusedExperts()

    def forward(self, hidden_states):
        return hidden_states


def test_reap_observation_active_experts_only_matches_metric_shape():
    moe = TinyMoE()
    moe._stratum_layer_idx = 0
    with torch.no_grad():
        moe.gate.weight.copy_(torch.tensor([
            [2.0, 0.0],
            [0.0, 2.0],
            [-2.0, -2.0],
        ]))

    assert patch_moe_block_for_reap_observation(moe, topk_capture=3) == 1
    hidden = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    moe(hidden)
    observations = pop_reap_observations(moe)
    assert len(observations) == 1

    obs = observations[0]
    assert obs["layer_idx"] == 0
    assert obs["total_tokens"] == 3
    assert obs["num_experts"] == 3
    assert obs["num_experts_per_tok"] == 2
    assert obs["expert_frequency"] == [3, 3, 0]
    assert obs["ean_sum"][0] > 0.0
    assert obs["ean_sum"][1] > obs["ean_sum"][0]
    assert obs["ean_sum"][2] == 0.0
    assert obs["weighted_ean_sum"][0] > 0.0
    assert obs["weighted_expert_frequency_sum"][1] > 0.0


def test_reap_observation_supports_tuple_router_and_fused_experts():
    moe = TinyFusedMoE()
    moe._stratum_layer_idx = 0
    with torch.no_grad():
        moe.gate.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
        moe.experts.gate_up_proj[0].copy_(torch.eye(2).repeat(2, 1))
        moe.experts.gate_up_proj[1].copy_((2.0 * torch.eye(2)).repeat(2, 1))
        moe.experts.down_proj[0].copy_(torch.eye(2))
        moe.experts.down_proj[1].copy_(torch.eye(2))

    assert patch_moe_block_for_reap_observation(moe, topk_capture=2) == 1
    hidden = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]])
    moe(hidden)
    obs = pop_reap_observations(moe)[0]

    assert obs["num_experts"] == 2
    assert obs["num_experts_per_tok"] == 1
    assert obs["expert_frequency"] == [1, 1]
    assert obs["ean_sum"][0] > 0.0
    assert obs["ean_sum"][1] > obs["ean_sum"][0]


def test_reap_accumulator_outputs_reap_mean():
    acc = ReapStatsAccumulator(
        model="tiny",
        num_layers=1,
        num_experts=2,
        num_experts_per_tok=1,
        router_topk_capture=2,
    )
    acc.update([
        {
            "layer_idx": 0,
            "total_tokens": 2,
            "expert_frequency": [1, 1],
            "pairwise_expert_frequency": [[2, 2], [2, 2]],
            "ean_sum": [4.0, 6.0],
            "weighted_ean_sum": [2.0, 3.0],
            "clipped_ean_sum": [4.0, 5.0],
            "clipped_weighted_ean_sum": [2.0, 2.5],
            "weighted_expert_frequency_sum": [0.5, 0.5],
            "norm_clip_threshold": [0.0, 5.0],
            "norm_clip_count": [0, 1],
            "max_activations": [4.0, 6.0],
        }
    ])
    data = acc.to_json_dict()
    layer = data["layers"]["0"]
    assert layer["ean_mean"] == [4.0, 6.0]
    assert layer["reap"] == [2.0, 3.0]
    assert layer["clipped_ean_mean"] == [4.0, 5.0]
    assert layer["clipped_reap"] == [2.0, 2.5]
    assert layer["spike_dependency"] == [1.0, 1.2]


def test_reap_observation_records_clipped_parallel_metric():
    moe = TinyMoE()
    moe._stratum_layer_idx = 0
    with torch.no_grad():
        moe.gate.weight.copy_(torch.tensor([
            [2.0, 0.0],
            [0.0, 2.0],
            [-2.0, -2.0],
        ]))

    assert patch_moe_block_for_reap_observation(
        moe,
        topk_capture=3,
        norm_clip_multiplier=1.0,
    ) == 1
    hidden = torch.tensor([[[1.0, 0.0], [0.0, 8.0], [1.0, 1.0]]])
    moe(hidden)
    obs = pop_reap_observations(moe)[0]
    assert "clipped_weighted_ean_sum" in obs
    assert "norm_clip_count" in obs
    assert obs["clipped_weighted_ean_sum"][1] <= obs["weighted_ean_sum"][1]
