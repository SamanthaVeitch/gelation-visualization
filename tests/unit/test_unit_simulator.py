"""Tests for unique radical-pair termination trials."""

import pytest
from scipy.spatial import cKDTree

from gelation_sim.config import SimulationConfig
from gelation_sim.model import Network, Particle
from gelation_sim.simulator import Simulator


class CountingRNG:
    """Provide deterministic termination trials and count draws."""

    def __init__(self, chance=0.99, reverse=False):
        self.chance = chance
        self.reverse = reverse
        self.draws = 0

    def shuffle(self, values):
        """Optionally reverse the randomized processing order."""
        if self.reverse:
            values.reverse()

    def random(self):
        """Return a fixed probability sample and count its use."""
        self.draws += 1
        return self.chance


def make_simulator(count, combination=0.0, reverse=False):
    """Construct nearby active radicals with deterministic RNG."""
    config = SimulationConfig(
        termination_combination_probability=combination,
        termination_disproportionation_probability=0.0,
    )

    particles = [
        Particle(
            id=index,
            species="initiator",
            position=[1.0 + index * 0.1, 1.0, 1.0],
            functionality=0,
            active_radical=True,
        )
        for index in range(count)
    ]

    network = Network(particles)
    simulator = Simulator(config, network=network)
    simulator.rng = CountingRNG(reverse=reverse)

    positions = [particle.position for particle in network.particles]
    tree = cKDTree(positions, boxsize=config.box_length_nm)

    return simulator, tree


@pytest.mark.parametrize("reverse", [False, True])
def test_failed_pair_is_tried_once(reverse):
    """Reject duplicate attempts for the same unordered pair."""
    simulator, tree = make_simulator(2, reverse=reverse)

    simulator._terminate_radicals(1, tree)

    assert simulator.rng.draws == 1
    assert simulator.events_log == []
    assert all(
        particle.active_radical
        for particle in simulator.network.particles
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_three_radicals_produce_three_pair_trials(reverse):
    """Evaluate every unique pair exactly once when all fail."""
    simulator, tree = make_simulator(3, reverse=reverse)

    simulator._terminate_radicals(1, tree)

    assert simulator.rng.draws == 3
    assert simulator.events_log == []


def test_successful_termination_deactivates_pair():
    """Ensure a successful combination cannot be repeated."""
    simulator, tree = make_simulator(2, combination=1.0)
    simulator.rng.chance = 0.5

    simulator._terminate_radicals(1, tree)

    assert simulator.rng.draws == 1
    assert len(simulator.events_log) == 1
    assert simulator.events_log[0] == [
        1, "termination_combination", 0, 1
    ]
    assert len(simulator.network.bond_records) == 1
    assert all(
        not particle.active_radical
        for particle in simulator.network.particles
    )
