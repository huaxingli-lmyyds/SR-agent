import json

import pytest

from agent.agents.communication import AgentTaskRequest
from agent.agents.hpo_agent import HPOAgent
from agent.hpo import StrategyProposal
from agent.memory import MemoryService
from agent.runners import RUNNER_ADAPTERS
from tests.fakes import FakeRunnerAdapter


@pytest.fixture
def campaign_run(tmp_path, minimal_config, dataset_dir, monkeypatch):
    runner = FakeRunnerAdapter()
    monkeypatch.setitem(RUNNER_ADAPTERS, "fake", runner)
    pairs = tmp_path / "validation.txt"
    pairs.write_text(
        "1 val1/a.wav val1/b.wav\n0 val1/a.wav val2/a.wav\n", encoding="utf-8"
    )
    agent = HPOAgent(
        config_path=str(minimal_config),
        runner="fake",
        verbose=False,
        experiments_dir=str(tmp_path / "experiments"),
        memory_service=MemoryService(tmp_path / "memory"),
        enable_llm_advisor=True,
    )
    monkeypatch.setattr(
        agent,
        "_planning_proposal",
        lambda *a, **k: StrategyProposal(action="keep_strategy"),
    )
    monkeypatch.setattr(agent, "_runtime_strategy_reviewer", lambda *a: None)
    calls = []
    original = runner.run_training

    def train(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "run_training", train)
    request = AgentTaskRequest(
        action="optimize_hyperparameters",
        objective="campaign control",
        context={
            "data_folder": str(dataset_dir),
            "sampler": "random_search",
            "pruner": "none",
            "controller_mode": "llm",
            "search_space": {
                "parameters": [
                    {
                        "name": "lr",
                        "parameter_type": "float",
                        "low": 0.0001,
                        "high": 0.003,
                    }
                ]
            },
            "budgets": [{"stage": "full", "epochs": 1, "data_fraction": 1.0}],
            "runtime_options": {
                "verification_config": str(minimal_config),
                "validation_pairs": str(pairs),
                "training_exclusion_pairs": str(pairs),
            },
        },
        budget={
            "max_training_runs": 4,
            "max_total_training_runs": 12,
            "max_studies": 3,
            "campaign_patience": 3,
        },
    )
    return agent, request, calls


def test_llm_compact_and_stop_affect_execution_and_survive_resume(
    campaign_run, monkeypatch
):
    agent, request, training = campaign_run
    reviews = []

    def choose(prompt):
        context = json.loads(prompt)["context"]
        reviews.append(context)
        return {
            "plan_id": "compact" if len(reviews) == 1 else "stop",
            "evidence_study_ids": [s["study_id"] for s in context["studies"]],
            "reason": "no confirmed improvement",
        }

    monkeypatch.setattr(agent, "_request_campaign_decision", choose)
    result = agent.execute_task(request)
    assert result.status == "success", result.error
    campaign = result.summary["campaign"]
    assert [s["training_runs"] for s in campaign["study_summaries"]] == [4, 2]
    assert len(training) == 6 and len(reviews) == 2
    assert campaign["stop_reason"] == "controller_stop"
    decision = campaign["study_summaries"][0]["continuation_decision"]
    assert (
        decision["applied"]
        and decision["actual_plan"]["max_training_runs"] == 2
    )
    resumed = agent.execute_task(
        AgentTaskRequest(
            action="optimize_hyperparameters",
            objective="resume stopped campaign",
            context={
                "resume_experiment_id": campaign["study_summaries"][-1][
                    "experiment_id"
                ]
            },
        )
    )
    assert resumed.status == "success", resumed.error
    assert not resumed.summary["campaign_continuation_pending"]
    assert len(training) == 6 and len(reviews) == 2


@pytest.mark.parametrize("mode", ["fixed", "rule"])
def test_non_llm_modes_never_call_campaign_model(
    campaign_run, monkeypatch, mode
):
    agent, request, training = campaign_run
    request.context["controller_mode"] = mode
    monkeypatch.setattr(
        agent, "_request_campaign_decision", lambda _: pytest.fail("LLM called")
    )
    result = agent.execute_task(request)
    assert result.status == "success", result.error
    assert len(result.summary["campaign"]["study_summaries"]) == 3
    if mode == "fixed":
        assert len(training) == 12
        assert all(
            "continuation_decision" not in s
            for s in result.summary["campaign"]["study_summaries"]
        )


def test_invalid_campaign_advice_falls_back_to_bounded_rule(
    campaign_run, monkeypatch
):
    agent, request, training = campaign_run
    monkeypatch.setattr(
        agent,
        "_request_campaign_decision",
        lambda _: {"plan_id": "stop", "max_training_runs": 999},
    )
    result = agent.execute_task(request)
    assert result.status == "success", result.error
    assert len(training) <= 12
    decision = result.summary["campaign"]["study_summaries"][0][
        "continuation_decision"
    ]
    assert decision["source"] == "rule" and decision["error"]


def test_interrupted_campaign_review_retries_without_retraining(
    campaign_run, monkeypatch
):
    agent, request, training = campaign_run

    def interrupt(_):
        raise KeyboardInterrupt()

    monkeypatch.setattr(agent, "_request_campaign_decision", interrupt)
    with pytest.raises(KeyboardInterrupt):
        agent.execute_task(request)
    eid = agent._resource_experiment_ids[-1]
    monkeypatch.setattr(
        agent,
        "_request_campaign_decision",
        lambda prompt: {"plan_id": "continue", "reason": "resume consultation",
                        "evidence_study_ids": [json.loads(prompt)["context"]["studies"][-1]["study_id"]]},
    )
    result = agent.execute_task(
        AgentTaskRequest(
            action="optimize_hyperparameters",
            objective="resume",
            context={"resume_experiment_id": eid},
        )
    )
    assert result.status == "success", result.error
    assert len(training) == 4
    decision = result.summary["campaign"]["study_summaries"][-1][
        "continuation_decision"
    ]
    assert decision["status"] == "decided" and decision["source"] == "llm"
    assert decision["consultation"]["attempts"] == 2


@pytest.mark.parametrize("total,expected", [(26, [13, 11]), (23, [13])])
def test_cross_stage_campaign_reserves_complete_promotion_brackets(
    campaign_run, monkeypatch, total, expected
):
    agent, request, training = campaign_run
    request.context.update(
        sampler="tpe",
        pruner="successive_halving",
        cross_stage_probes=True,
        budgets=[
            {"stage": str(n), "epochs": n, "data_fraction": 1.0}
            for n in (1, 2, 3)
        ],
    )
    request.budget.update(
        max_training_runs=13,
        max_total_training_runs=total,
        max_studies=2,
        initial_trial_count=9,
        promotion_limits=[3, 1],
        candidate_batch_size=3,
    )
    monkeypatch.setattr(
        agent,
        "_request_cross_stage_proposal",
        lambda _: pytest.fail("tied scores have no ranking contrast"),
    )

    def compact(prompt):
        context = json.loads(prompt)["context"]
        return {
            "plan_id": "compact",
            "reason": "retain full confirmation at lower cost",
            "evidence_study_ids": [context["studies"][-1]["study_id"]],
        }

    monkeypatch.setattr(agent, "_request_campaign_decision", compact)
    result = agent.execute_task(request)
    assert result.status == "success", result.error
    assert [
        s["training_runs"]
        for s in result.summary["campaign"]["study_summaries"]
    ] == expected
    assert len(training) == sum(expected)
    if total == 23:
        assert (
            result.summary["campaign"]["stop_reason"]
            == "no_feasible_next_study"
        )


@pytest.mark.parametrize("pruner", ["none", "successive_halving"])
def test_boundary_changes_budget_pruner_and_executes_bounded_validation(campaign_run, monkeypatch, pruner):
    agent, request, training = campaign_run
    request.context.update(sampler="tpe", pruner="successive_halving",
        budgets=[{"stage": "screen", "epochs": 1, "data_fraction": 1.0},
                 {"stage": "full", "epochs": 3, "data_fraction": 1.0}],
        validation_max_runs=2,
        next_study_plans={"plan_full": {"pruner": "none", "sampler": "tpe",
            "budgets": [{"stage": "full", "epochs": 3, "data_fraction": 1.0}],
            "initial_trial_count": 2, "promotion_limits": []}})
    if pruner == "successive_halving":
        request.context["next_study_plans"]["plan_full"].update(pruner=pruner, reduction_factor=2,
            promotion_limits=[1], budgets=[{"stage": "later_screen", "epochs": 2, "data_fraction": 1.0},
                {"stage": "full", "epochs": 3, "data_fraction": 1.0}])
    request.budget.update(max_training_runs=4, initial_trial_count=3, promotion_limits=[1],
                          max_total_training_runs=10, max_studies=3)
    seen = []
    def choose(prompt):
        evidence = json.loads(prompt)["context"]
        seen.append(evidence)
        return {"plan_id": "validate_pair" if len(seen) == 1 else "plan_full",
                "evidence_study_ids": [evidence["studies"][-1]["study_id"]],
                "reason": "test missing late evidence then full-budget exploration"}
    monkeypatch.setattr(agent, "_request_campaign_decision", choose)
    result = agent.execute_task(request)
    assert result.status == "success", result.error
    summaries = result.summary["campaign"]["study_summaries"]
    assert [s["training_runs"] for s in summaries] == [4, 2, 2 if pruner == "none" else 3]
    assert len(training) == (8 if pruner == "none" else 9)
    assert summaries[1]["campaign_validation"]["reason"] == "missing_final_budget_evidence"
    assert len(summaries[1]["validation_outcome"]["observations"]) == 2
    assert "validate_pair" not in seen[1]["plans"]  # Campaign-wide diagnostic cap exhausted.
    assert [s["pruner"] for s in summaries] == ["successive_halving", "none", pruner]
    assert summaries[0]["confirmation_signature"] == summaries[2]["confirmation_signature"]
    actual = summaries[1]["continuation_decision"]["actual_plan"]
    assert actual["budgets"] == [{"max_duration_seconds": None, **b}
        for b in request.context["next_study_plans"]["plan_full"]["budgets"]]
    assert actual["promotion_limits"] == ([] if pruner == "none" else [1])


def test_campaign_resume_continues_remaining_studies_without_retraining(campaign_run, monkeypatch):
    agent, request, training = campaign_run
    request.context["continue_campaign_on_resume"] = True
    def interrupt(_):
        raise KeyboardInterrupt()
    monkeypatch.setattr(agent, "_request_campaign_decision", interrupt)
    with pytest.raises(KeyboardInterrupt):
        agent.execute_task(request)
    eid = agent._resource_experiment_ids[-1]
    assert len(training) == 4
    monkeypatch.setattr(agent, "_request_campaign_decision", lambda prompt: {
        "plan_id": "continue", "reason": "continue persisted campaign",
        "evidence_study_ids": [json.loads(prompt)["context"]["studies"][-1]["study_id"]]})
    result = agent.execute_task(AgentTaskRequest(action=request.action, objective="resume",
        context={"resume_experiment_id": eid}))
    assert result.status == "success", result.error
    assert len(training) == 12
    assert len(result.summary["campaign"]["study_summaries"]) == 3
    assert result.summary["campaign"]["stop_reason"] == "max_studies_reached"


@pytest.mark.parametrize('invalid', ['final_budget', 'run_cap', 'outside_domain'])
def test_campaign_protocol_rejected_before_training(campaign_run, invalid):
    agent, request, training = campaign_run
    request.context['next_study_plans'] = {'plan_test': {
        'sampler': 'tpe', 'pruner': 'none', 'initial_trial_count': 2,
        'budgets': [{'stage': 'full', 'epochs': 1, 'data_fraction': 1.0}]}}
    if invalid == 'final_budget':
        request.context['next_study_plans']['plan_test']['budgets'][0]['epochs'] = 99
    elif invalid == 'run_cap':
        request.context['next_study_plans']['plan_test']['initial_trial_count'] = 99
    else:
        request.context['allowed_search_space'] = {'parameters': [
            {'name': 'lr', 'parameter_type': 'float', 'low': 0.001, 'high': 0.002}]}
    result = agent.execute_task(request)
    assert result.status == 'failed'
    assert training == []


@pytest.mark.parametrize("total,used,studies", [(5, 4, 1), (6, 6, 2), (7, 7, 2)])
def test_fixed_campaign_does_not_launch_incomplete_bracket(campaign_run, total, used, studies):
    agent, request, training = campaign_run
    request.context.update(controller_mode='fixed', sampler='tpe', pruner='successive_halving',
        budgets=[{'stage': 'screen', 'epochs': 1, 'data_fraction': 1.0},
                 {'stage': 'full', 'epochs': 3, 'data_fraction': 1.0}])
    request.budget.update(max_training_runs=4, max_total_training_runs=total,
                          initial_trial_count=3, promotion_limits=[1])
    result = agent.execute_task(request)
    assert result.status == 'success', result.error
    assert len(training) == used
    assert len(result.summary['campaign']['study_summaries']) == studies


@pytest.mark.parametrize('resume', [False, True])
def test_adaptive_campaign_applies_domain_and_sampler_changes_with_cooldown(
    campaign_run, monkeypatch, resume
):
    from copy import deepcopy
    from agent.hpo import HPOService
    from agent.utils import ExperimentTracker

    agent, request, training = campaign_run
    request.context.update(campaign_adaptation={}, continue_campaign_on_resume=True)
    request.context['allowed_search_space'] = deepcopy(request.context['search_space'])
    request.context['allowed_search_space']['parameters'][0]['high'] = .006
    request.budget.update(max_training_runs=6, max_total_training_runs=24, max_studies=4, campaign_patience=10)
    reviews = []
    interrupted = []

    def choose(prompt):
        context = json.loads(prompt)['context']
        index = len(context['studies'])
        if resume and index == 2 and not interrupted:
            interrupted.append(1)
            raise KeyboardInterrupt()
        reviews.append(context)
        response = dict(plan_id='compact', evidence_study_ids=[context['studies'][-1]['study_id']],
                        reason='test observed configuration sensitivity')
        if index in (1, 3):
            response['adaptation'] = dict(sampler_profile='tpe_multivariate' if index == 1 else 'gp',
                space_changes={'lr': {'low': .0001, 'high': .004}} if index == 1 else {},
                evidence_trial_ids=[context['adaptation']['top_trials'][0]['trial_id']],
                hypothesis='a different model can exploit the accumulated history',
                expected_effect='lower confirmed validation EER at the same full budget')
        return response

    monkeypatch.setattr(agent, '_request_campaign_decision', choose)
    if resume:
        with pytest.raises(KeyboardInterrupt):
            agent.execute_task(request)
        trained = len(training)
        result = agent.execute_task(AgentTaskRequest(action='optimize_hyperparameters', objective='resume',
            context={'resume_experiment_id': agent._resource_experiment_ids[-1]}))
        assert len(training) > trained
    else:
        result = agent.execute_task(request)
    assert result.status == 'success', result.error
    summaries = result.summary['campaign']['study_summaries']
    assert len(summaries) == 4
    assert [c['adaptation']['eligible'] for c in reviews] == [True, False, True]
    assert all(s['continuation_decision']['source'] == 'llm' for s in summaries[:-1])
    assert summaries[0]['continuation_decision']['actual_plan']['sampler_config']['multivariate']
    assert summaries[1]['adaptation_outcome']['actual_space']['parameters'][0]['high'] == .004
    assert 'adaptation_outcome' not in summaries[2]
    assert summaries[3]['adaptation_outcome']['actual_sampler'] == 'gp'
    assert summaries[2]['continuation_decision']['actual_plan']['candidate_batch_size'] == 1
    service = HPOService(ExperimentTracker(agent.experiments_dir))
    last = service.load_study(summaries[-1]['experiment_id'])
    assert last.scheduler_state['campaign_boundary_only']
    assert len(service.compatible_warm_start_trials(last)) >= 5
    assert len(training) == sum(s['training_runs'] for s in summaries) <= 24
