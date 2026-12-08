"""
The training module: the training episode loop, Testing Points, saving the best weights and snapshots, and records.

Every algorithm plugs in through an `AlgorithmAdapter`; the module never looks inside it.

Event order (the contract every adapter relies on):
    training episode: reset(testing=False) -> per step: explore -> env.step -> observe(testing=False)
                      -> end_episode(testing=False)
    Testing Point:    reset(testing=True)  -> per step: greedy  -> env.step -> observe(testing=True)
                      -> end_episode(testing=True)
In testing mode an adapter only computes its test records: nothing enters a training buffer and nothing is updated.
"""
from __future__ import annotations

import json
import logging
import typing
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from RL.record import Record

BEST_WEIGHTS_NAME = "model_BestSavingRatio.pt"
SNAPSHOT_INTERVAL = 100


@dataclass
class Schedule:
    num_episodes: int    # training episodes
    test_frequency: int  # one Testing Point every `test_frequency` training episodes


@dataclass
class GreedyDecision:
    action: int
    option: typing.Optional[int]  # Option-Critic only
    raw_preference: typing.Any    # Action Preference: Q values (DQN), logits (PPO), the chosen option's logits (OC)
    vis_values: typing.Any        # the Action Preference normalized for display (colours the design-process frames)


@dataclass
class Transition:
    structure_before: typing.Any  # the structure the action was chosen on
    action: int
    reward: float
    structure_after: typing.Any
    done: bool


class AlgorithmAdapter(typing.Protocol):
    def reset(self, testing: bool) -> None:
        """Called at the start of every episode (training episode, Testing Point, Rollout)."""

    def explore(self, structure) -> int:
        """Training-time action (exploration)."""

    def greedy(self, structure) -> GreedyDecision:
        """Greedy action, shared by Testing Points and Rollouts."""

    def observe(self, transition: Transition, testing: bool) -> None:
        """One step of experience. Training mode: decide whether to update (as before). Testing mode: test records only."""

    def end_episode(self, testing: bool) -> None:
        """End of episode. Training mode: algorithms that update per episode do it here. Testing mode: test records only."""

    def save(self, path: Path) -> None: ...

    def load(self, path: Path) -> None: ...

    def records(self) -> typing.Dict[str, typing.Any]:
        """Every record the adapter has accumulated: name -> JSON-serializable structure (written as record_<name>.txt)."""


def _run_episode(adapter: AlgorithmAdapter, env, rec: Record, episode: int, testing: bool, logger: logging.Logger) -> None:
    adapter.reset(testing=testing)
    structure = env.reset(testing=testing)
    rec.record_in_beginning(structure, testing=testing)
    label = f"Testing Point (episode {episode})" if testing else f"Episode: {episode}"
    design_step = 0
    done = False
    while not done:
        structure_before = deepcopy(structure)
        action = adapter.greedy(structure).action if testing else adapter.explore(structure)
        structure, reward, done, fail_name, fail_reason = env.step(structure, action)
        design_step += 1
        logger.info(f"{label}, Design Step: {design_step:3d}, action: {action:3d}, reward: {reward:4f}, accumulate_score: {sum(env.reward_record):.4f} [ORIGINAL]")
        if env.saved_material_record_SCWB and env.saved_material_record_SCWB[-1] != 0:
            actions_SCWB = '_'.join([str(a) for a in env.update_actions_record_SCWB[-1]])
            logger.info(f"{label}, Design Step: {design_step:3d}, action: {actions_SCWB}, reward_volume: {env.saved_material_record_SCWB[-1]:4f}, accumulate_score_volume: {sum(env.saved_material_record_SCWB):.4f} [SCWB]")
        adapter.observe(Transition(structure_before, action, reward, structure, done), testing=testing)
    adapter.end_episode(testing=testing)

    # the final design: a failed check withdraws the last step; reaching the minimum section keeps it
    final_structure = structure if fail_reason == "minimum_section" else structure_before
    logger.info(f"{label}, final design: {final_structure.story_level_sections}, fail name: {fail_name}, fail reason: {fail_reason}")
    rec.record_in_end(final_structure, env, testing=testing)

    logger.critical(f"{label}, score: {sum(env.reward_record):.3f}")
    logger.critical(f"{label}, saved_material: {sum(env.saved_material_record):.3f}, saved_material_SCWB: {sum(env.saved_material_record_SCWB):.3f}")
    logger.critical(f"{label}, total_reduction_amount: {env.material_usage_record[0] - env.material_usage_record[-1]:.3f}\n\n\n")


def _output_records(rec: Record, adapter: AlgorithmAdapter, run_dir: Path) -> None:
    rec.output(run_dir)
    for name, record in adapter.records().items():
        with open(run_dir / f"record_{name}.txt", "w") as f:
            json.dump(record, f)


def saving_ratio(initial_volume: float, final_volume: float) -> float:
    return (initial_volume - final_volume) / initial_volume


def train(adapter: AlgorithmAdapter, env, run_dir: Path, schedule: Schedule, logger: logging.Logger) -> Record:
    """
    Run `schedule.num_episodes` training episodes with a Testing Point every `schedule.test_frequency` episodes.

    Saves into `run_dir / "models"`: the best weights (the Testing Point with the highest Saving Ratio,
    the earlier one on a tie; ADR-0001) and a snapshot every 100 training episodes.
    """
    run_dir = Path(run_dir)
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    rec = Record()
    best_saving_ratio = None
    for i in range(schedule.num_episodes):
        episode = i + 1
        _run_episode(adapter, env, rec, episode, testing=False, logger=logger)

        if episode % schedule.test_frequency == 0:
            _run_episode(adapter, env, rec, episode, testing=True, logger=logger)
            ratio = saving_ratio(rec.testing_record["initial_volume"][-1], rec.testing_record["final_volume"][-1])
            logger.critical(f"Testing Point (episode {episode}), Saving Ratio: {ratio:.4f}")
            _output_records(rec, adapter, run_dir)
            if best_saving_ratio is None or ratio > best_saving_ratio:
                best_saving_ratio = ratio
                adapter.save(model_dir / BEST_WEIGHTS_NAME)
                logger.critical(f"Best weights updated at episode {episode}")

        if episode % SNAPSHOT_INTERVAL == 0:
            adapter.save(model_dir / f"model_Episode{episode}.pt")
    return rec
