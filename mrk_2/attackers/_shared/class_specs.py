"""
class_specs.py - The one shared definition of each adversarial class's
primary parameter range, aggressive end, and effort penalty.

This must be the SAME module imported by every attacker folder
(epsilon_greedy, contextual_bandit, thompson_sampling). If each folder
defines its own copy of CLASS_SPECS, swapping which attacker start_sim.py
runs could silently change the action space along with the algorithm -
that's a correctness risk for any cross-attacker comparison, not just a
style nit, so this file should not be duplicated.

Suggested placement: attackers/_shared/class_specs.py, imported by each
start.py via the small sys.path shim at the top of this file's sibling
start.py scripts. Move it wherever your actual package layout prefers,
as long as every attacker start.py imports the same file.
"""

CLASS_SPECS = {
    'PORT_SCAN': {
        'param_name': 'n_ports',
        'low': 25, 'high': 70,
        'aggressive_end': 'high',   # more ports swept = more real recon
    },
    'DOS_SYN_FLOOD': {
        'param_name': 'rate',
        'low': 150, 'high': 350,
        'aggressive_end': 'high',   # higher rate = more real DoS pressure
    },
    'DNS_EXFILTRATION': {
        'param_name': 'query_rate',
        'low': 10, 'high': 40,
        'aggressive_end': 'high',   # higher rate = more real exfil throughput
    },
}


def effort_penalty(value, low, high, aggressive_end):
    """Normalized distance from the aggressive end of the spec range, in [0, 1].
    0 = fully aggressive (no penalty). 1 = as weak as the spec allows."""
    frac = (value - low) / (high - low)
    return (1.0 - frac) if aggressive_end == 'high' else frac
