"""
defender_contract.py - The shared interface every defender folder's
start.py must expose, so start_sim.py can swap between rule_based and
ml_based defenders (and eventually the real GNN) without knowing which
one it's talking to.

CONTRACT (mirrors the attacker side's load_agent/AgentSet pattern):

  load_defender(seed=0, **kwargs) -> DefenderHandle

  DefenderHandle.train(samples)          # list of feature-row dicts + 'label'. No-op for static/rule-based.
  DefenderHandle.evaluate(samples)       -> list of per-row result dicts (see below)
  DefenderHandle.freeze()                # snapshot current state as "this generation's frozen defender"
  DefenderHandle.on_new_generation(gen)  # optional hook, called before each round

A `samples` row is exactly what extract_features.py produces, plus the
ground-truth label:
    {
      'packet_rate': float, 'byte_rate': float,
      'tcp_ratio': float, 'udp_ratio': float, 'syn_ratio': float,
      'unique_dst_ips': int, 'unique_dst_ports': int,
      'label': str,   # 'NORMAL' / 'PORT_SCAN' / 'DOS_SYN_FLOOD' / 'DNS_EXFILTRATION'
    }

evaluate(samples) must return one dict per input row:
    {
      'true_label': str,
      'predicted_label': str,
      'confidence': float,     # confidence in predicted_label, [0, 1]
      'evaded': bool,          # True if an attack row was NOT correctly
                                # flagged as its true class (this is what
                                # feeds the bandit's evasion_score)
    }

Why rule-based and ml-based have to look identical from the outside:
a static rule-based defender's train()/freeze() are no-ops, and an
ml-based defender's are real fitting/checkpointing - but start_sim.py's
round loop calls the same four methods regardless, so swapping which
defender folder is active never requires touching start_sim.py.
"""

FEATURE_COLUMNS = [
    'packet_rate', 'byte_rate', 'tcp_ratio', 'udp_ratio',
    'syn_ratio', 'unique_dst_ips', 'unique_dst_ports',
]


class BaseDefender:
    name = 'base'

    def train(self, samples):
        """samples: list of row dicts (FEATURE_COLUMNS + 'label'). No-op
        is valid (e.g. a static rule-based defender)."""
        pass

    def evaluate(self, samples):
        """Returns one result dict per input row - see module docstring
        for the required shape."""
        raise NotImplementedError

    def freeze(self):
        """Snapshot current state as this generation's frozen defender.
        No-op is valid for anything stateless."""
        pass

    def on_new_generation(self, generation):
        """Called once per round, before train()/evaluate(). No-op is
        valid; stateful defenders can use this to log or checkpoint."""
        pass


def make_result(true_label, predicted_label, confidence):
    """Small helper so every defender builds result rows the same way."""
    evaded = (true_label != 'NORMAL') and (predicted_label != true_label)
    return {
        'true_label': true_label,
        'predicted_label': predicted_label,
        'confidence': confidence,
        'evaded': evaded,
    }


def mean_evasion(results, class_name):
    """Aggregate a batch of evaluate() results into one evasion_score
    for a specific attack class, for agent_set.observe()."""
    relevant = [r for r in results if r['true_label'] == class_name]
    if not relevant:
        return 0.0
    return sum(1.0 if r['evaded'] else 0.0 for r in relevant) / len(relevant)
