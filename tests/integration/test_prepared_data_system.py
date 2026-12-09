import csv
import json
from pathlib import Path
from threading import Event
from concurrent.futures import ThreadPoolExecutor
import pytest

from agent.agents.communication import AgentTaskRequest, AgentTaskResult
from agent.agents.coordination import AgentRegistration
from agent.agents.data_processing_agent import DataProcessingAgent
from agent.agents.hpo_agent import HPOAgent
from agent.agents.orchestrator import CoordinatorAgent
from agent.data_processing.preparation import prepare_audio
from agent.memory import MemoryService
from agent.runners import RUNNER_ADAPTERS
from tests.fakes import FakeRunnerAdapter
from tests.unit.test_audio_preparation import labelled_options, raw_audio


def test_independent_data_agent_runs_publish_the_same_prepared_version(tmp_path, minimal_config):
    source = raw_audio(tmp_path / "raw")
    requests = []
    for _ in range(2):
        agent = DataProcessingAgent(config_path=str(minimal_config), experiments_dir=tmp_path / "data",
                                    memory_service=MemoryService(tmp_path / "memory"))
        result = agent.execute_task(AgentTaskRequest(agent.action, "prepare raw audio", context={
            "data_folder": str(source), "data_processing": {"prepare": {"seed": 5}},
        }))
        assert result.status == "success", result.error
        eid = result.experiment_ids["data_processing"]
        record = agent.tracker.get_experiment(eid)
        operations = record["extensions"]["data_lifecycle"]["operation_results"]
        preparation = next(op for op in operations if op["operation"] == "prepare_speaker_dataset")
        requests.append((eid, preparation["details"]["cache_reused"], result.summary["data_handoff"]))
    assert requests[0][0] != requests[1][0]
    assert [item[1] for item in requests] == [False, True]
    for key in ("dataset_id", "dataset_version", "prepared_data", "consumer_uri"):
        assert requests[0][2][key] == requests[1][2][key]
    for invalid_id in ("../other", "absent_record"):
        rejected = agent.execute_task(AgentTaskRequest(agent.action, "reuse data experiment",
            context={"data_folder": str(source)}, experiment_ids={"data_processing": invalid_id}))
        assert rejected.status == "failed" and "data_processing experiment" in rejected.error
    assert not (tmp_path / "other").exists()


def test_data_agent_rejects_changed_labels_on_publication_reuse(tmp_path, minimal_config):
    source = tmp_path / "corpus"
    raw_audio(source / "speech")
    options = labelled_options(source)
    agent = DataProcessingAgent(config_path=str(minimal_config), experiments_dir=tmp_path / "data",
                                memory_service=MemoryService(tmp_path / "memory"))
    context = {"data_folder": str(source), "data_processing": {"prepare": options}}
    first = agent.execute_task(AgentTaskRequest(agent.action, "prepare labelled corpus", context=context))
    assert first.status == "success", first.error
    labels = source / "labels.csv"
    labels.write_text(labels.read_text().replace(",validation", ",TEMP").replace(",test", ",validation").replace(",TEMP", ",test"))
    reused = agent.execute_task(AgentTaskRequest(agent.action, "prepare labelled corpus", context=context,
                                               experiment_ids=first.experiment_ids))
    assert reused.status == "failed" and "inputs changed" in reused.error


@pytest.mark.parametrize("manifest_import", [False, True])
def test_raw_audio_to_hpo_and_registered_evaluation_agent(
    tmp_path, minimal_config, monkeypatch, manifest_import
):
    source = tmp_path / "raw"
    raw_audio(source / "speech" if manifest_import else source)
    preparation = labelled_options(source) if manifest_import else {}
    trained, evaluated = [], []

    class Runner(FakeRunnerAdapter):
        def run_training(self, config_path, overrides):
            assert overrides["skip_prep"] is True
            assert overrides["sample_rate"] == 16000
            with Path(overrides["train_annotation"]).open() as stream:
                rows = list(csv.DictReader(stream))
            assert overrides["out_n_neurons"] == len(
                {r["spk_id"] for r in rows}
            )
            assert not str(overrides["data_folder"]) == str(source)
            trained.append(overrides)
            return super().run_training(config_path, overrides)

    class Evaluation:
        def execute_task(self, request):
            previous = request.context["previous_results"]
            assert previous["hpo_agent"]["status"] == "success"
            prepared = request.context["data_handoff"]["prepared_data"]
            assert (
                request.context["hpo_feedback"]["protocol_sha256"]
                == prepared["protocol_sha256"]
            )
            assert (Path(prepared["root"]) / "final_test_pairs.txt").is_file()
            evaluated.append(request)
            return AgentTaskResult("success", request_id=request.request_id)

    monkeypatch.setitem(RUNNER_ADAPTERS, "prepared_fake", Runner())
    coordinator = CoordinatorAgent(
        config_path=str(minimal_config),
        output_dir=str(tmp_path / "run"),
        runner="prepared_fake",
        implementation="fake",
        verbose=False,
    )
    coordinator.register_agent(
        AgentRegistration(
            "evaluation_agent",
            ("evaluate",),
            Evaluation,
            requires=("hpo_agent",),
        )
    )
    result = coordinator.run(
        context={
            "data_folder": str(source),
            "data_processing": {"prepare": {"seed": 42, **preparation}},
            "controller_mode": "fixed",
            "strategy": "random_search",
            "search_space": {
                "parameters": [
                    {
                        "name": "lr",
                        "parameter_type": "categorical",
                        "choices": [0.001],
                    }
                ]
            },
            "budgets": [{"stage": "full", "epochs": 1}],
            "runtime_options": {
                "verification_config": str(minimal_config),
                "device": "cpu",
            },
        },
        budget={"max_training_runs": 1, "max_retries": 0},
    )
    assert result.status == "success", [r for r in result.task_results]
    assert len(trained) == len(evaluated) == 1
    record = json.loads(
        next(
            (tmp_path / "run/hpo").glob("*/experiment_record.json")
        ).read_text()
    )
    runtime = record["execution"]["training_runtime_options"]
    assert runtime["prepared_data"]["root"] == trained[0]["data_folder"]
    assert "final_test_pairs" not in runtime
    experiment = next(
        (tmp_path / "run/hpo").glob("*/experiment_record.json")
    ).parent.name
    resumed = coordinator.run(context={"resume_experiment_id": experiment})
    assert resumed.status == "success", resumed.task_results
    assert len(trained) == 1 and len(evaluated) == 2


def test_data_experiment_retries_reuse_only_the_bound_publication(tmp_path, minimal_config, monkeypatch):
    from agent.data_processing.workflow import DataProcessingWorkflow
    raw = raw_audio(tmp_path / "raw")
    agent = DataProcessingAgent(config_path=str(minimal_config), experiments_dir=tmp_path / "data",
                                memory_service=MemoryService(tmp_path / "memory"))

    def submit(seed, eid=None):
        return agent.execute_task(AgentTaskRequest(agent.action, "prepare", context={
            "data_folder": str(raw), "data_processing": {"prepare": {"seed": seed}},
        }, experiment_ids={"data_processing": eid} if eid else {}))

    entered, release = Event(), Event()
    original = DataProcessingWorkflow.run
    def wait_for_retry(workflow, state):
        entered.set()
        assert release.wait(8)
        return original(workflow, state)
    monkeypatch.setattr(DataProcessingWorkflow, "run", wait_for_retry)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(submit, 3)
        try:
            assert entered.wait(8)
            concurrent = submit(4)
            assert concurrent.status == "failed" and "already running a task" in concurrent.error
        finally:
            release.set()
        initial = first.result()
    assert initial.status == "success", initial.error
    eid = initial.experiment_ids["data_processing"]
    path = tmp_path / "data" / eid / "dataset_versions/dataset_version.json"
    before = path.read_bytes()
    monkeypatch.setattr(DataProcessingWorkflow, "run", lambda *args: (_ for _ in ()).throw(AssertionError("reprocessed")))
    again = submit(3, eid)
    assert again.summary["reused_publication"]
    assert again.summary["data_handoff"] == initial.summary["data_handoff"]
    changed = submit(4, eid)
    assert changed.status == "failed" and "inputs changed" in changed.error
    assert path.read_bytes() == before
    agent.tracker.update_data_processing_experiment(eid, status="running")
    assert submit(3, eid).status == "success"
    assert agent.tracker.get_experiment(eid)["status"] == "success"
    audio = next(Path(initial.summary["data_handoff"]["consumer_uri"]).rglob("*.wav"))
    audio.write_bytes(b"damaged")
    damaged = submit(3, eid)
    assert damaged.status == "failed" and "prepared audio changed" in damaged.error


def test_direct_hpo_adopts_prepared_folder_and_rejects_protocol_override(
    tmp_path, minimal_config, monkeypatch
):
    root = tmp_path / "prepared"
    prepare_audio(raw_audio(tmp_path / "raw"), root)
    trained = []

    class Runner(FakeRunnerAdapter):
        def run_training(self, config_path, overrides):
            trained.append(overrides)
            return super().run_training(config_path, overrides)

    monkeypatch.setitem(RUNNER_ADAPTERS, "prepared_fake", Runner())
    agent = HPOAgent(
        config_path=str(minimal_config), runner="prepared_fake", verbose=False,
        experiments_dir=str(tmp_path / "hpo"), memory_service=MemoryService(tmp_path / "memory"),
    )
    context = {
        "data_folder": str(root), "controller_mode": "fixed", "sampler": "random_search",
        "budgets": [{"stage": "full", "epochs": 1}],
    }

    def run(**runtime):
        return agent.execute_task(AgentTaskRequest(
            "optimize_hyperparameters", "use the published validation protocol",
            context={**context, "runtime_options": {"verification_config": str(minimal_config), **runtime}},
            budget={"max_training_runs": 1},
        ))

    rejected = run(validation_pairs=str(root / "final_test_pairs.txt"))
    assert rejected.status == "failed" and "validation_pairs conflicts" in rejected.error
    assert not trained
    accepted = run()
    assert accepted.status == "success", accepted.error
    assert len(trained) == 1 and Path(trained[0]["train_annotation"]) == root / "train.csv"
    assert accepted.summary["data_handoff"]["prepared_data"]["root"] == str(root)


def test_prepared_data_campaign_promotion_and_coordinator_resume(tmp_path, minimal_config, monkeypatch):
    from agent.hpo.service import HPOService
    from agent.utils import ExperimentTracker

    raw = raw_audio(tmp_path / "raw")
    train_roots = []
    class Runner(FakeRunnerAdapter):
        def run_training(self, config_path, overrides):
            train_roots.append(overrides["data_folder"])
            return super().run_training(config_path, overrides)

    monkeypatch.setitem(RUNNER_ADAPTERS, "prepared_fake", Runner())
    output = tmp_path / "run"
    coordinator = CoordinatorAgent(config_path=str(minimal_config), output_dir=str(output),
                                  runner="prepared_fake", implementation="fake", verbose=False)
    result = coordinator.run(context={
        "data_folder": str(raw), "data_processing": {"prepare": {"seed": 42}},
        "primary_metric": "min_dcf", "controller_mode": "rule",
        "sampler": "random_search", "pruner": "successive_halving",
        "search_space": {"parameters": [{"name": "lr", "parameter_type": "float", "low": .0001, "high": .001}]},
        "budgets": [{"stage": "screen", "epochs": 1}, {"stage": "full", "epochs": 2}],
        "runtime_options": {"verification_config": str(minimal_config), "device": "cpu"},
    }, budget={"max_training_runs": 4, "max_studies": 2, "max_total_training_runs": 8,
               "initial_trial_count": 3, "promotion_limits": [1], "max_retries": 0})
    assert result.status == "success", result.task_results
    ids = result.task_results[-1]["experiment_ids"]["campaign"]
    service = HPOService(ExperimentTracker(output / "hpo"))
    assert len(ids) == 2 and len(set(train_roots)) == 1 and Path(train_roots[0]) != raw
    for eid in ids:
        study = service.load_study(eid)
        assert study.objectives[0].metric == "min_dcf"
        assert service.load_trial(eid, study.best_trial_id).rung == 1
    before = list(train_roots)
    resumed = coordinator.run(context={"resume_experiment_id": ids[0], "resume_campaign": True})
    assert resumed.status == "success" and train_roots == before
    assert [row["agent_type"] for row in resumed.task_results] == ["hpo_agent"]
    manage = coordinator.manage_tracker.get_experiment(resumed.experiment_id)["task"]
    assert manage["dataset"] == train_roots[0] and manage["primary_metric"] == "min_dcf"
