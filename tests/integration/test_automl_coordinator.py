from agent.agents.orchestrator import CoordinatorAgent
from tests.unit.test_audio_preparation import raw_audio
from tests.unit.test_automl_workflow import Executor


def test_real_data_agent_to_resumable_automl_loop(tmp_path, minimal_config):
    raw = raw_audio(tmp_path / "raw")
    executor = Executor()
    coordinator = CoordinatorAgent(config_path=str(minimal_config), output_dir=str(tmp_path / "run"),
                                   runner="fake", enable_llm_advisor=False, verbose=False)
    specification = {"data_folder": str(raw), "verification_config": str(minimal_config),
        "controller_mode": "rule", "data_policies": ["full"],
        "stage_limits": {"training_seconds": 10, "evaluation_seconds": 10},
        "training": {"epochs": 3, "optimizer_updates": 2, "parameters": {"seed": 11, "step_size": 1}},
        "limits": {"max_actions": 8, "max_training_runs": 3, "max_evaluations": 4,
                   "max_wall_seconds": 300, "max_gpu_hours": 1}, "preparation_seconds": 60}
    result = coordinator.run_automl(specification, executor_factory=lambda *args, **kwargs: executor)
    assert result["status"] == "success"
    assert executor.calls == ["train_adapt", "confirm_train", "confirm_train"]
    assert result["resources"]["training_runs"] == 3
    resumed = coordinator.run_automl(specification, resume=True, executor_factory=lambda *args, **kwargs: executor)
    assert resumed["manage_experiment_id"] == result["manage_experiment_id"]
    assert executor.calls == ["train_adapt", "confirm_train", "confirm_train"]
