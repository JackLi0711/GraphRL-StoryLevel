"""Seam A: the training module (RL.training.train) driven by a fake environment and a fake adapter.

執行（repo 根目錄，conda `pytorch` 環境）:
    python -m pytest RL/tests

不跑 OpenSees、不需 GPU、不讀 Results/；只看 Run 目錄中產出的檔案與 adapter 收到的事件。
"""
import json
import logging
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from RL import training  # noqa: E402

RECORD_FIELDS = ["geometry", "initial_design", "initial_volume", "score", "final_design", "final_volume",
                 "action", "action_SCWB", "saved_material", "saved_material_SCWB", "fail_name", "fail_reason"]
INITIAL_SECTIONS = [2, 2]
BASE_VOLUME = 10.0
INITIAL_VOLUME = BASE_VOLUME + sum(INITIAL_SECTIONS)  # 14 m3


class FakeStructure:
    """Two groups; volume = 10 + sum of section indexes, so each section step saves 1 m3."""

    def __init__(self, sections):
        self.story_level_sections = list(sections)
        self.x_span_num, self.z_span_num, self.story_num = 1, 1, 1
        self.x_span_lens, self.z_span_lens, self.story_height = [6000], [8000], 3200

    def calculate_material_usage(self):
        return BASE_VOLUME + sum(self.story_level_sections)


class FakeEnv:
    """Each episode follows a script of step outcomes: "pass", "fail" (check fails) or "min" (minimum section).

    Like the real Environment, a failed step still changes the structure but its records are popped.
    """

    def __init__(self, training_script=("pass", "fail"), testing_scripts=None, testing_initial_designs=None):
        self.training_script = list(training_script)
        self.testing_scripts = list(testing_scripts or [])
        self.testing_initial_designs = list(testing_initial_designs or [])
        self.resets = []  # True for testing resets

    def reset(self, testing=False):
        self.resets.append(testing)
        sections = INITIAL_SECTIONS
        if testing:
            self._script = list(self.testing_scripts.pop(0)) if self.testing_scripts else ["pass", "fail"]
            if self.testing_initial_designs:
                sections = self.testing_initial_designs.pop(0)
        else:
            self._script = list(self.training_script)
        structure = FakeStructure(sections)
        self.reward_record = []
        self.saved_material_record, self.saved_material_record_SCWB = [], []
        self.material_usage_record = [structure.calculate_material_usage()]
        self.update_actions_record, self.update_actions_record_SCWB = [], []
        return structure

    def step(self, structure, action):
        outcome = self._script.pop(0)
        structure.story_level_sections[action] -= 1
        self.saved_material_record.append(1.0)
        self.saved_material_record_SCWB.append(0.0)
        self.material_usage_record.append(structure.calculate_material_usage())
        self.update_actions_record.append(action)
        self.update_actions_record_SCWB.append([])
        if outcome == "fail":
            for record in (self.saved_material_record, self.saved_material_record_SCWB, self.material_usage_record,
                           self.update_actions_record, self.update_actions_record_SCWB):
                record.pop(-1)
            self.reward_record.append(0.0)
            done, fail_name, fail_reason = True, "1.2DL+1.6LL", "drift"
        else:
            self.reward_record.append(1.0)
            done = outcome == "min"
            fail_name, fail_reason = None, ("minimum_section" if done else None)
        if done:
            self.fail_name, self.fail_reason = fail_name, fail_reason
        return structure, self.reward_record[-1], done, fail_name, fail_reason


class FakeAdapter:
    """Records every event; a training-mode episode end counts as one update.

    Saved weights hold the update count, so a weight file tells which Testing Point it came from.
    """

    def __init__(self):
        self.events = []
        self.updates = 0
        self.records_ = {"losses": {"actor": [], "critic": []}, "returns": {"train": [], "test": []}}

    def reset(self, testing):
        self.events.append(("reset", testing))

    @staticmethod
    def _first_reducible(structure):
        return next(i for i, s in enumerate(structure.story_level_sections) if s > 0)

    def explore(self, structure):
        self.events.append(("explore",))
        return self._first_reducible(structure)

    def greedy(self, structure):
        self.events.append(("greedy",))
        action = self._first_reducible(structure)
        return training.GreedyDecision(action=action, option=None, raw_preference=[0.0, 1.0], vis_values=[0.0, 1.0])

    def observe(self, transition, testing):
        self.events.append(("observe", testing))

    def end_episode(self, testing):
        self.events.append(("end", testing))
        if testing:
            self.records_["returns"]["test"].append([1.0])
        else:
            self.updates += 1
            self.records_["losses"]["actor"].append(0.1 * self.updates)
            self.records_["losses"]["critic"].append(0.2 * self.updates)
            self.records_["returns"]["train"].append([1.0, 0.0])

    def save(self, path):
        Path(path).write_text(json.dumps({"updates": self.updates}))

    def load(self, path):
        self.updates = json.loads(Path(path).read_text())["updates"]

    def records(self):
        return self.records_


def run(tmp_path, num_episodes=10, test_frequency=2, env=None, adapter=None):
    env = env or FakeEnv()
    adapter = adapter or FakeAdapter()
    schedule = training.Schedule(num_episodes=num_episodes, test_frequency=test_frequency)
    training.train(adapter, env, tmp_path, schedule, logging.getLogger("test_training"))
    return env, adapter


def read_json(path):
    return json.loads(Path(path).read_text())


def test_testing_record_has_one_entry_per_testing_point_with_unchanged_fields(tmp_path):
    run(tmp_path, num_episodes=10, test_frequency=2)

    testing_record = read_json(tmp_path / "testing_record.txt")
    assert list(testing_record) == RECORD_FIELDS
    assert all(len(testing_record[field]) == 5 for field in RECORD_FIELDS)
    training_record = read_json(tmp_path / "training_record.txt")
    assert list(training_record) == RECORD_FIELDS
    assert len(training_record["score"]) == 10


# Testing Point scripts (initial design [2, 2], volume 14 m3; each passed step saves 1 m3).
# A wrong final-design rule (keeping the failed step) would give: first-step fail -> [1, 2], 3 passes then fail -> [0, 0].
FIRST_STEP_FAILS = ["fail"]                         # final [2, 2] (initial design), Saving Ratio 0
TWO_PASSES_THEN_FAIL = ["pass", "pass", "fail"]     # final [0, 2], Saving Ratio 2/14
THREE_PASSES_THEN_FAIL = ["pass", "pass", "pass", "fail"]  # final [0, 1], Saving Ratio 3/14 (wrong rule: 4/14)
MINIMUM_SECTION = ["pass", "pass", "pass", "min"]   # final [0, 0] (design after the last step), Saving Ratio 4/14


def saving_ratios(testing_record):
    return [(i - f) / i for i, f in zip(testing_record["initial_volume"], testing_record["final_volume"])]


def test_final_design_for_each_way_an_episode_ends(tmp_path):
    env = FakeEnv(testing_scripts=[TWO_PASSES_THEN_FAIL, FIRST_STEP_FAILS, MINIMUM_SECTION, THREE_PASSES_THEN_FAIL])
    run(tmp_path, num_episodes=8, test_frequency=2, env=env)

    testing_record = read_json(tmp_path / "testing_record.txt")
    assert testing_record["final_design"] == [[0, 2], [2, 2], [0, 0], [0, 1]]
    assert testing_record["final_volume"] == [12.0, 14.0, 10.0, 11.0]
    assert saving_ratios(testing_record) == pytest.approx([2 / 14, 0.0, 4 / 14, 3 / 14])


def best_weights_updates(run_dir):
    """The fake adapter's weights hold its update count = training episodes before that Testing Point."""
    return read_json(run_dir / "models" / "model_BestSavingRatio.pt")["updates"]


def test_best_weights_come_from_the_testing_point_with_highest_saving_ratio(tmp_path):
    # Testing Points after episodes 2, 4, 6, 8. With the wrong final-design rule, episode 2's Testing Point
    # (3 passes then fail) would tie with episode 6's and win as the earlier one.
    env = FakeEnv(testing_scripts=[THREE_PASSES_THEN_FAIL, FIRST_STEP_FAILS, MINIMUM_SECTION, TWO_PASSES_THEN_FAIL])
    run(tmp_path, num_episodes=8, test_frequency=2, env=env)

    assert best_weights_updates(tmp_path) == 6


def test_best_weights_compare_saving_ratio_not_saved_volume(tmp_path):
    # episode 2: initial [6, 6] (22 m3), saves 3 m3 -> 3/22 = 0.136; episode 4: initial [2, 2] (14 m3), saves 2 m3 -> 2/14 = 0.143
    env = FakeEnv(testing_scripts=[THREE_PASSES_THEN_FAIL, TWO_PASSES_THEN_FAIL],
                  testing_initial_designs=[[6, 6], [2, 2]])
    run(tmp_path, num_episodes=4, test_frequency=2, env=env)

    assert saving_ratios(read_json(tmp_path / "testing_record.txt")) == pytest.approx([3 / 22, 2 / 14])
    assert best_weights_updates(tmp_path) == 4


def test_snapshots_every_100_training_episodes_and_only_the_new_file_names(tmp_path):
    run(tmp_path, num_episodes=250, test_frequency=50)

    model_files = sorted(p.name for p in (tmp_path / "models").iterdir())
    assert model_files == ["model_BestSavingRatio.pt", "model_Episode100.pt", "model_Episode200.pt"]
    # saved through the adapter, at the right time
    assert read_json(tmp_path / "models" / "model_Episode100.pt")["updates"] == 100
    assert read_json(tmp_path / "models" / "model_Episode200.pt")["updates"] == 200


def test_adapter_records_are_written_as_they_are(tmp_path):
    run(tmp_path, num_episodes=4, test_frequency=2)

    # grouped by category (like PPO / OC losses)
    assert read_json(tmp_path / "record_losses.txt") == {"actor": pytest.approx([0.1, 0.2, 0.3, 0.4]),
                                                         "critic": pytest.approx([0.2, 0.4, 0.6, 0.8])}
    # nested arrays split into train / test
    assert read_json(tmp_path / "record_returns.txt") == {"train": [[1.0, 0.0]] * 4, "test": [[1.0]] * 2}


TRAINING_EPISODE = [("reset", False), ("explore",), ("observe", False), ("explore",), ("observe", False), ("end", False)]
TESTING_POINT = [("reset", True), ("greedy",), ("observe", True), ("greedy",), ("observe", True), ("end", True)]


def test_event_order_and_testing_points_leave_training_untouched(tmp_path):
    env, adapter = run(tmp_path, num_episodes=4, test_frequency=2)

    assert adapter.events == (TRAINING_EPISODE * 2 + TESTING_POINT) * 2
    assert env.resets == [False, False, True] * 2
    assert adapter.updates == 4  # one per training episode; Testing Points trigger none


def test_best_weights_keep_the_earlier_testing_point_on_a_tie(tmp_path):
    env = FakeEnv(testing_scripts=[TWO_PASSES_THEN_FAIL, MINIMUM_SECTION, FIRST_STEP_FAILS, MINIMUM_SECTION])
    run(tmp_path, num_episodes=8, test_frequency=2, env=env)

    assert best_weights_updates(tmp_path) == 4
