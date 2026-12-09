import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from agent.hpo.confirmation import reserve, summarize, select_candidates
from agent.hpo.campaign import CampaignPolicy
from agent.hpo.contracts import Objective, OptimizationCampaign, TrialBudget
from agent.hpo.execution_options import normalize_options, resume_options
from agent.agents.hpo_preview import preview_plan


def test_confirmation_preserves_explicit_search_and_total_cap():
    campaign = OptimizationCampaign(Objective("eer", "min"), max_total_training_runs=13,
                                    control_state={"per_study_limit": 13})
    reserve(campaign, {"confirmation_enabled": True}, {"initial_trial_count": 9}, [TrialBudget("full", epochs=1)])
    assert campaign.control_state["confirmation"]["status"] == "skipped"
    preview = preview_plan({"strategy": "successive_halving", "runtime_options": {"confirmation_enabled": True}},
                           {"max_training_runs": 13, "max_studies": 1})
    assert preview["search_total_cap"] + preview["confirmation"]["reserved_runs"] == 13
    assert sum(preview["promotion_limits"]) + preview["initial_candidates"] <= preview["search_runs_per_study_cap"]


def test_confirmation_incomplete_never_ranks():
    groups = [{"experiment_id": "a", "parameters": {}, "observations": [
        {"status": "completed", "metric": .2, "seed": 1, "trial_id": "t"}]}]
    assert summarize(groups, [1, 2, 3], Objective("eer", "min"))["confirmed_best"] is None
    complete = summarize(groups, [1], Objective("eer", "min"))
    assert complete["confirmed_best"]["mean"] == .2
    assert complete["groups"][0]["std"] is None
    groups[0]["observations"][0]["metrics"] = {"eer": .2, "min_dcf": .45}
    groups[0]["observations"].append({"status": "completed", "metric": .1, "seed": 2,
                                     "trial_id": "t2", "metrics": {"eer": .1, "min_dcf": .25}})
    summary = summarize(groups, [1, 2], Objective("eer", "min"))
    assert summary["confirmed_best"]["metric_means"] == pytest.approx({"eer": .15, "min_dcf": .35})
    del groups[0]["observations"][0]["metrics"]["min_dcf"]
    assert "min_dcf" not in summarize(groups, [1, 2], Objective("eer", "min"))["confirmed_best"]["metric_means"]


def test_no_boundary_consultation_when_all_remaining_runs_are_reserved():
    campaign = OptimizationCampaign(Objective("eer", "min"), max_studies=3,
        max_total_training_runs=8, study_summaries=[{"training_runs": 2, "improved": True}],
        control_state={"confirmation": {"reserved_runs": 6}})
    assert not CampaignPolicy().should_continue(campaign)
    assert campaign.stop_reason == "max_total_training_runs_reached"


def test_confirmation_never_fills_vacancies_with_partial_budget_manifests():
    full = TrialBudget("final", epochs=5, data_fraction=1)
    low = TrialBudget("short", epochs=1, data_fraction=.25)
    rows = [("study", SimpleNamespace(trial_id=str(i), status="completed", budget=budget,
             parameters={"lr": i}, metrics={"eer": score}))
            for i, (budget, score) in enumerate([(full, .1), (low, .01), (low, .02)])]
    assert select_candidates(rows, Objective("eer", "min"), 2, full.to_dict()) == rows[:1]


@pytest.mark.parametrize("options", [
    {"max_concurrent_trials": 2}, {"gpu_pool": [0, 0]}, {"gpu_pool": [0], "gpus_per_trial": 2},
    {"gpu_pool": [0], "ddp_devices": [0]}, {"max_concurrent_trials": True}, {"confirmation_seeds": 0}])
def test_invalid_execution_options_fail_before_training(options):
    with pytest.raises(ValueError):
        normalize_options(options)


def test_resume_inherits_but_rejects_changed_protocol():
    saved = {"max_concurrent_trials": 2, "gpu_pool": [0, 1], "gpus_per_trial": 1}
    assert resume_options({}, saved)["gpu_pool"] == [0, 1]
    with pytest.raises(ValueError):
        resume_options({"gpu_pool": [2, 3]}, saved)


def test_continuation_rejects_changed_semantics_before_execution(tmp_path):
    from agent.runners.continuation_state import bind_continuation
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"signature": {"world_size": 1, "train_manifest": "a"}}))
    params = {}
    bind_continuation(params, {"enabled": True, "manifest": str(manifest)},
                      {"world_size": 2, "train_manifest": "b"})
    assert not params["hpo_continuation"]["enabled"]
    assert params["hpo_continuation"]["reason"] == "prepared_training_semantics_changed"


def test_comparison_arms_share_budget_and_isolate_protocol():
    from scripts.experiments.run_hpo_optimization_comparison import plans
    request = {"context": {"strategy": "successive_halving"},
               "budget": {"max_training_runs": 13, "max_gpu_hours": 2}}
    arms = plans(request)
    assert set(arms) == {"legacy", "p0", "full"}
    assert all(arm["request"]["budget"] == request["budget"] for arm in arms.values())
    assert arms["legacy"]["preview"]["checkpoint_evaluations_per_trial_max"] == 1
    assert arms["p0"]["preview"]["checkpoint_evaluations_per_trial_max"] == 3
    assert arms["full"]["preview"]["confirmation"]["reserved_runs"] == 6
    assert "runtime_options" not in request["context"]


def test_controller_comparison_pairs_search_and_training_seeds_with_common_protocol():
    from scripts.experiments.run_hpo_optimization_comparison import plans
    request = {"comparison": "controllers", "seeds": [11, 22], "budget": {"max_training_runs": 13},
               "context": {"sampler": "tpe", "pruner": "successive_halving", "cross_stage_probes": True}}
    arms = plans(request)
    assert len(arms) == 6
    for seed in request["seeds"]:
        for mode in ("fixed", "rule", "llm"):
            arm = arms[f"{mode}_seed_{seed}"]["request"]
            assert arm["budget"] == request["budget"]
            context = arm["context"]
            assert context["controller_mode"] == mode and context["sampler"] == "tpe"
            assert context["runtime_options"]["training_seed"] == context["hpo_seed"] == seed
            assert arm["enable_llm_advisor"] == context["cross_stage_probes"] == (mode == "llm")


def test_cumulative_ablation_preserves_frozen_protocol_and_resource_limits():
    from scripts.experiments.run_hpo_optimization_comparison import plans
    from pathlib import Path
    import json
    path = Path(__file__).resolve().parents[2] / "configs/experiments/controller_comparison_vox1.json"
    arms = plans(json.loads(path.read_bytes()), ablations=True)
    assert len(arms) == 12
    per_seed = [arm for name, arm in arms.items() if name.endswith("_seed_11")]
    assert [len(a["request"]["context"]["cross_stage_decisions"]) for a in per_seed] == [0, 1, 2, 3]
    assert all(arm["preview"] == per_seed[0]["preview"] for arm in per_seed)
    assert all(arm["request"]["context"]["controller_mode"] == "llm" for arm in per_seed)


def test_system_comparison_preflight_checks_heldout_before_any_run(tmp_path, capsys, minimal_config):
    from scripts.experiments.run_hpo_optimization_comparison import main
    template = Path(__file__).resolve().parents[2] / "configs/experiments/system_decisions_vox1.json"
    request = json.loads(template.read_bytes())
    validation, heldout, exclusions = [tmp_path / name for name in ("val.txt", "test.txt", "exclude.txt")]
    validation.write_text("1 v1/a.wav v1/b.wav\n0 v1/a.wav v2/a.wav\n")
    heldout.write_text("1 t1/a.wav t1/b.wav\n0 t1/a.wav t2/a.wav\n")
    exclusions.write_text(validation.read_text() + heldout.read_text())
    request["config_path"] = str(minimal_config)
    request["budget"]["max_gpu_hours"] = 1
    request["context"]["data_folder"] = str(tmp_path)
    request["context"]["runtime_options"].update(verification_config=str(minimal_config),
        validation_pairs=str(validation), training_exclusion_pairs=str(exclusions))
    request["heldout_test_pairs"] = str(heldout)
    path, output = tmp_path / "request.json", tmp_path / "runs"
    args = ["--request", str(path), "--output", str(output)]
    path.write_text(json.dumps(request))
    assert main([*args, "--check-inputs"]) == 0
    assert json.loads(capsys.readouterr().out)["arms"] == 18
    assert not output.exists()
    exclusions.write_text(validation.read_text())
    with pytest.raises(ValueError, match="cover all held-out"):
        main([*args, "--execute"])
    del request["heldout_test_pairs"]
    path.write_text(json.dumps(request))
    with pytest.raises(SystemExit):
        main([*args, "--check-inputs"])
    assert not output.exists()
