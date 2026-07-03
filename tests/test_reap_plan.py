from stratum.reap.plan import PlanOptions, make_plan
from stratum.reap.scoring import ScoreWeights


def test_reap_plan_keeps_high_robust_score_and_remaps():
    reap_stats = {
        "num_layers": 1,
        "num_experts": 4,
        "num_experts_per_tok": 3,
        "observed_sequences": 2,
        "observed_tokens": 10,
        "layers": {
            "0": {
                "expert_frequency": [10, 10, 2, 10],
                "reap": [1.0, 9.0, 0.7, 0.8],
                "clipped_reap": [1.0, 0.9, 0.7, 0.8],
                "spike_dependency": [1.0, 10.0, 1.0, 1.0],
            }
        },
    }
    router_stats = {
        "layers": {
            "0": {
                "expert_rank_hist": [
                    [10, 0, 0, 0],
                    [0, 10, 0, 0],
                    [0, 0, 0, 8],
                    [0, 0, 10, 0],
                ]
            }
        }
    }

    plan = make_plan(
        reap_stats=reap_stats,
        router_stats=router_stats,
        hf_model="deepreinforce-ai/Ornith-1.0-35B",
        options=PlanOptions(
            target_num_experts=3,
            target_top_k=3,
            weights=ScoreWeights(reap=1.0, usage=0.0, backup=0.5, spike=0.5),
        ),
    )
    layer = plan["layers"]["0"]
    assert layer["keep_experts"] == [0, 2, 3]
    assert layer["drop_experts"] == [1]
    assert layer["router_remap"] == {"0": 0, "2": 1, "3": 2}


def test_reap_plan_can_infer_keep_count_from_model_name():
    reap_stats = {
        "num_layers": 1,
        "num_experts": 10,
        "num_experts_per_tok": 3,
        "layers": {
            "0": {
                "expert_frequency": [1] * 10,
                "reap": list(range(10)),
                "clipped_reap": list(range(10)),
            }
        },
    }
    plan = make_plan(
        reap_stats=reap_stats,
        router_stats=None,
        hf_model="model-35B",
        options=PlanOptions(target_total_b=28, target_top_k=4),
    )
    assert plan["target"]["num_experts"] == 8
    assert len(plan["layers"]["0"]["keep_experts"]) == 8
