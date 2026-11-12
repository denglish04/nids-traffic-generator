#!/usr/bin/env python3
"""
start.py (epsilon_greedy) - Persistent, non-stationary epsilon-greedy
bandits for the attacker side of the curriculum, exposed through the
shared attacker contract so start_sim.py can load this interchangeably
with contextual_bandit/start.py and thompson_sampling/start.py.

CONTRACT (same five methods every attacker start.py must expose):

  load_agent(seed=0, lam=0.3, **kwargs) -> AgentSet

  AgentSet.default(class_name)        -> {param_name: value}   # round 0 only
  AgentSet.select(class_name)         -> (arm_id, {param_name: value})
  AgentSet.observe(class_name, arm_id, evasion_score)           # reward computed internally
  AgentSet.notify_new_generation()                               # fans out to every class's bandit
  AgentSet.summary()

start_sim.py never needs to know this is epsilon-greedy underneath, or
that there are three separate per-class bandits inside AgentSet - it
only ever calls these five methods, the same way it would against
Thompson sampling or a contextual bandit.

Design decisions this preserves from the earlier discussion:
  - Arms are discretized bins across each class's primary spec
    parameter, defined once in class_specs.py (shared across all three
    attacker folders, not redefined here).
  - Reward = evasion_score - lambda * effort_penalty, lambda FIXED
    per run.
  - Bandit state PERSISTS across freeze/retrain cycles via a
    constant-alpha update (reward distribution is non-stationary
    across defender generations).
  - A short forced-exploration bump fires right after each new
    generation instead of a full epsilon reset.
  - Each per-class bandit owns its own seeded RNG, derived from one
    master seed passed into load_agent(), for reproducibility.

Run standalone (python3 start.py) for a demo against a stub defender,
useful for testing this file in isolation before start_sim.py exists.
"""

import argparse
import os
import sys

import numpy as np

# --- import the SHARED class spec, not a local copy ------------------------
# Adjust SHARED_DIR if class_specs.py lives somewhere else in your tree;
# every attacker start.py must point at the same file.
SHARED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '_shared'))
if SHARED_DIR not in sys.path:
    sys.path.insert(0, SHARED_DIR)
try:
    from class_specs import CLASS_SPECS, effort_penalty
except ImportError:
    # Fallback so this file still runs standalone if class_specs.py hasn't
    # been moved into place yet. Remove this fallback once the shared
    # module is wired up - a local copy drifting from the shared one is
    # exactly the correctness risk this contract is meant to avoid.
    from class_specs import CLASS_SPECS, effort_penalty  # noqa: F401


# --------------------------------------------------------------------------
# Arm: one discretized parameter bin, with persistent non-stationary value estimate
# --------------------------------------------------------------------------

class Arm:
    def __init__(self, value, low, high, aggressive_end):
        self.value = value
        self.effort = effort_penalty(value, low, high, aggressive_end)
        self.mean = 0.0
        self.N = 0

    def update(self, reward, alpha):
        self.N += 1
        self.mean += alpha * (reward - self.mean)


# --------------------------------------------------------------------------
# BanditAgent: one per attack class (internal - AgentSet is the public surface)
# --------------------------------------------------------------------------

class BanditAgent:
    def __init__(self, class_name, n_bins=5, eps=0.1, alpha=0.1, lam=0.3,
                 post_freeze_eps=0.4, post_freeze_pulls=10, seed=0):
        spec = CLASS_SPECS[class_name]
        self.class_name = class_name
        self.param_name = spec['param_name']
        self.low = spec['low']
        self.high = spec['high']
        self.eps_base = eps
        self.alpha = alpha
        self.lam = lam
        self.post_freeze_eps = post_freeze_eps
        self.post_freeze_pulls = post_freeze_pulls
        self._post_freeze_remaining = 0
        self.rng = np.random.default_rng(seed)

        bin_values = np.linspace(spec['low'], spec['high'], n_bins)
        self.arms = [Arm(v, spec['low'], spec['high'], spec['aggressive_end'])
                     for v in bin_values]

        self.history = []  # (generation, arm_index, value, evasion, effort, reward)
        self.generation = 0

    def default_value(self):
        """Round-0 behavior: a plain random draw across the spec range,
        not an arm pull - no learning has happened yet."""
        return float(self.rng.uniform(self.low, self.high))

    def notify_new_generation(self):
        self.generation += 1
        self._post_freeze_remaining = self.post_freeze_pulls

    def select_arm(self):
        eps = self.post_freeze_eps if self._post_freeze_remaining > 0 else self.eps_base
        if self._post_freeze_remaining > 0:
            self._post_freeze_remaining -= 1

        if self.rng.random() < eps:
            idx = int(self.rng.integers(0, len(self.arms)))
        else:
            idx = int(np.argmax([a.mean for a in self.arms]))
        return idx, self.arms[idx].value

    def observe(self, arm_index, evasion_score):
        arm = self.arms[arm_index]
        reward = evasion_score - self.lam * arm.effort
        arm.update(reward, self.alpha)
        self.history.append((self.generation, arm_index, arm.value,
                              evasion_score, arm.effort, reward))
        return reward

    def summary(self):
        print(f'\n[{self.class_name}] ({self.param_name}) after '
              f'{sum(a.N for a in self.arms)} pulls, generation {self.generation}:')
        for a in self.arms:
            print(f'  {self.param_name}={a.value:7.1f}  effort={a.effort:.2f}  '
                  f'mean_reward={a.mean:+.3f}  N={a.N}')


# --------------------------------------------------------------------------
# AgentSet: the public contract start_sim.py actually talks to
# --------------------------------------------------------------------------

class AgentSet:
    """Holds one BanditAgent per adversarial class and exposes the five
    methods start_sim.py needs, with no knowledge required of how many
    classes there are or what's happening inside each one."""

    def __init__(self, seed=0, lam=0.3, alpha=0.1, eps=0.1, n_bins=5,
                 post_freeze_eps=0.4, post_freeze_pulls=10):
        self.agents = {
            cls: BanditAgent(cls, n_bins=n_bins, eps=eps, alpha=alpha, lam=lam,
                              post_freeze_eps=post_freeze_eps,
                              post_freeze_pulls=post_freeze_pulls,
                              seed=seed + i)
            for i, cls in enumerate(CLASS_SPECS)
        }

    def default(self, class_name):
        """Round 0: fixed/undetermined-by-learning traffic. Returns a
        dict keyed by the class's param_name, ready to hand straight to
        traffic_gen.py as a CLI override."""
        agent = self.agents[class_name]
        return {agent.param_name: agent.default_value()}

    def select(self, class_name):
        """Rounds 1..K: bandit-chosen traffic. Returns (arm_id, params_dict)."""
        agent = self.agents[class_name]
        arm_id, value = agent.select_arm()
        return arm_id, {agent.param_name: value}

    def observe(self, class_name, arm_id, evasion_score):
        return self.agents[class_name].observe(arm_id, evasion_score)

    def notify_new_generation(self):
        for agent in self.agents.values():
            agent.notify_new_generation()

    def summary(self):
        for agent in self.agents.values():
            agent.summary()


def load_agent(seed=0, lam=0.3, alpha=0.1, eps=0.1, n_bins=5, **kwargs):
    """The contract entry point start_sim.py imports and calls."""
    return AgentSet(seed=seed, lam=lam, alpha=alpha, eps=eps, n_bins=n_bins, **kwargs)


# --------------------------------------------------------------------------
# Standalone demo: stub frozen-defender scorer, runnable without start_sim.py
# --------------------------------------------------------------------------

def _stub_defender_score(class_name, value, generation, rng):
    spec = CLASS_SPECS[class_name]
    frac = (value - spec['low']) / (spec['high'] - spec['low'])
    base_detection = 0.15 + 0.12 * generation
    detection_prob = np.clip(base_detection + 0.5 * frac, 0, 0.95)
    return 0.0 if rng.random() < detection_prob else 1.0


def _run_demo(n_generations=6, pulls_per_generation=200, lam=0.3, seed=42):
    agent_set = load_agent(seed=seed, lam=lam)
    score_rng = np.random.default_rng(seed + 999)

    for gen in range(n_generations):
        agent_set.notify_new_generation()
        for class_name in CLASS_SPECS:
            for _ in range(pulls_per_generation):
                arm_id, params = agent_set.select(class_name)
                value = next(iter(params.values()))
                evasion = _stub_defender_score(class_name, value, gen, score_rng)
                agent_set.observe(class_name, arm_id, evasion)

    agent_set.summary()
    return agent_set


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--generations', type=int, default=6)
    p.add_argument('--pulls-per-generation', type=int, default=200)
    p.add_argument('--lambda', dest='lam', type=float, default=0.3)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    _run_demo(args.generations, args.pulls_per_generation, args.lam, args.seed)


if __name__ == '__main__':
    main()
