"""
- Take User Input
- Number of/Paths to Offensive Agents
- Number of/Paths to Defensive Models
- Network Topology Type
- K - # of Testing Rounds
"""


"""
Training Loop:

(Base:Start) Round 0.
  1. Spin Up Network.
  2. Run attacks at rate defaults as a base for RL-agents
  3. Train GNN's on Data.
  4. Feed Rule-based & GNN's accuracy & attack effectiveness to RL-agents.

(Inductive) Round 1 - K.
Round k:
  1. Attacker phase:  GNN_k frozen, RL trains against it (inner loop)
  2. Evaluation:      freeze the RL policy, generate fresh traffic with new
                      seeds, record detection rate and attack success
  3. Defender phase:  add Round k's attack traffic (labeled) to the GNN's
                      training set (plus replay buffer), retrain → GNN_{k+1}
  4. Round k+1:       RL warm-starts and adapts against GNN_{k+1}
"""

## Take network topology type as Input
## pass to ./topology_gen/router_wsl_topo.py as net type argument 


## give attack package to RL-agents with defualt rates. 
## run attacks on network, generate and label dataset 1. 

## Evaluate rule based. 
## Evaluate GNN. Evalaute Rule based. 

## Retrain RL-agents evaluate rule-based and Gnn models 
## Add new agent traffic to dataset + replay buffer . retrain 
## Repeat 
"""

from topology_gen/router_wsl_topo import {run, parse_arguments}
from attackers/CyberBattleSim import load_agent
from defenders/nids import training
    network = run(parse_arguments)

    agent = load_agent(attacks)
    agent.attack(network)

    print("csv saved to {}")
    results = training(csv).results

    for i in range(# of rounds)
        agent.retrain(results)
        results = training(csv).results

                                ████
      ████            ███████
    ████████        ████▓▓▓▓███
  ████▓▓▓▓████    ████▓▓▓▓▓▓███
  ████▓▓▓▓████████████▓▓▓▓████      
    ████▓▓▓▓██████████████████      
      ████▓▓▓▓▓▓▓▓████▓▓▓▓▓▓████    
    ████▓▓  ▓▓▓▓██▓▓▓▓▓▓▓▓▓▓▓▓████  
  ████▓▓    ▓▓██▓▓▓▓▓▓▓▓▓▓▓▓▓▓████  
  ████▓▓  ▓▓▓▓██▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓████
████▓▓    ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓████
████▓▓  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓████
████▓▓  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓████  
████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓████  
  ████▓▓  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓████  
  ████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓████    
  ████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓████    
    ████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓████      
      ████▓▓▓▓▓▓▓▓▓▓▓▓██████        
        ████▓▓▓▓▓▓████████          
          ████████████              
            ██████                  

            Given that this is the engine behind the simulation 

"""

#!/usr/bin/env python3
"""
compare_defenders.py - Run the identical bandit curriculum against two (or
more) defenders with the same seed, and compare mean evasion rate per
class, generation by generation. This is the "which defender holds up
longer/best" comparison.

Usage:
  python3 compare_defenders.py --defenders rule_based,gnn \
      --generations 10 --pulls-per-generation 200 --lambda 0.3 --seed 42
"""
#!/usr/bin/env python3
"""
start_sim.py - The engine. Spins up a network, runs attacker traffic
through it, extracts features, trains/evaluates a defender, and feeds
scores back to the attacker - repeated for K rounds.

Round 0 (base):
  1. Spin up the network.
  2. Run every class's attacker at its DEFAULT parameters (no learning
     yet) -> dataset_0, labeled.
  3. Every requested defender trains on dataset_0 and freezes -> gen 0.
  4. (No bandit update here - round 0 just bootstraps the defender(s)
     before any attacker learning starts.)

Round k = 1..K (inductive):
  1. Attacker phase:  defender frozen from round k-1. For
                       --pulls-per-round pulls per class, the attacker
                       selects an arm, that arm's traffic is generated
                       for real, extracted, and scored against the
                       frozen defender; reward flows back via
                       agent_set.observe().
  2. Evaluation:      attacker frozen (no further observe() calls),
                       fresh traffic generated with a different seed,
                       scored the same way, logged as held-out
                       generalization (not used for training).
  3. Defender phase:  round k's attacker-phase traffic (labeled) is
                       added to the defender's own train() call (which
                       folds it into its replay buffer per the
                       contract), defender retrains and freezes -> gen k.

Usage:
  sudo python3 start_sim.py \
      --topology "4x25" \
      --attacker attackers/epsilon_greedy \
      --defenders defenders/rule_based/NIDS,defenders/ml_based/randomforest \
      --rounds 10 --pulls-per-round 3 --window 5 --seed 42 \
      --out-dir ./run_output
"""

import argparse
import csv
import importlib.util
import os
import sys

TOPOLOGY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'topology_gen')
sys.path.insert(0, TOPOLOGY_DIR)

import dataset_topology as topo  # noqa: E402
import extract_features  # noqa: E402

DEFENDERS_SHARED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     'defenders', '_shared')
sys.path.insert(0, DEFENDERS_SHARED_DIR)
from defender_contract import mean_evasion  # noqa: E402


# --------------------------------------------------------------------------
# Dynamic loading of attacker / defender folders by path
# --------------------------------------------------------------------------

def _load_module(folder_path, filename='start.py'):
    file_path = os.path.join(folder_path, filename)
    module_name = os.path.basename(os.path.normpath(folder_path)) + '_start'
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_attacker(path, seed, lam):
    module = _load_module(path)
    return module.load_agent(seed=seed, lam=lam)


def load_defenders(paths, seed):
    defenders = {}
    for path in paths:
        module = _load_module(path)
        name = os.path.basename(os.path.normpath(path))
        defenders[name] = module.load_defender(seed=seed)
    return defenders


# --------------------------------------------------------------------------
# Writing the "currently active parameter" traffic_gen.py reads per pull
# --------------------------------------------------------------------------

def write_active_params(calibration_path, class_name, param_name, value):
    """traffic_gen.py reads this file fresh on every subprocess launch
    (one host = one fresh python3 process), so overwriting it right
    before each pull is how the bandit's chosen value actually reaches
    the traffic generator - reusing the exact mechanism
    calibrate_gen1.py already built, just rewritten every pull instead
    of once."""
    import json
    data = {}
    if os.path.exists(calibration_path):
        with open(calibration_path) as f:
            data = json.load(f)
    data[class_name] = {'param_name': param_name, 'best_value': value}
    with open(calibration_path, 'w') as f:
        json.dump(data, f, indent=2)


def get_calibration_path():
    """traffic_gen.py defines CALIBRATION_PATH itself; import it rather
    than hardcoding the filename a second time, so there's one source
    of truth for where the "active rate" file lives."""
    tg = _load_module(TOPOLOGY_DIR, filename='traffic_gen.py')
    return tg.CALIBRATION_PATH


# --------------------------------------------------------------------------
# One pull: generate real traffic for (class_name, value), extract features
# --------------------------------------------------------------------------

def run_pull(calibration_path, pcap_dir, round_id, class_name, param_name, value,
             attacker_hosts, server_ip, window):
    mode = topo.CLASSES[class_name]
    write_active_params(calibration_path, class_name, param_name, value)

    pcaps = topo.run_round(pcap_dir, round_id, class_name, mode,
                            attacker_hosts, server_ip, window)

    rows = []
    for h in attacker_hosts:
        pcap_path = pcaps[h.name]
        if not os.path.exists(pcap_path) or os.path.getsize(pcap_path) <= 24:
            continue
        rows.extend(extract_features.extract(pcap_path, window, only_src={h.IP()}))
        if os.path.exists(pcap_path):
            os.remove(pcap_path)

    for row in rows:
        row['label'] = class_name
    return rows


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------

class RunLog:
    def __init__(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, 'round_log.csv')
        self.fields = ['round', 'phase', 'defender_name', 'class_name',
                       'arm_id', 'param_name', 'value', 'n_rows', 'mean_evasion']
        self._new = not os.path.exists(self.path)

    def write(self, **kwargs):
        with open(self.path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fields)
            if self._new:
                writer.writeheader()
                self._new = False
            writer.writerow(kwargs)


# --------------------------------------------------------------------------
# Main engine
# --------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--topology', default='1x25')
    p.add_argument('--attacker', required=True, help='path to an attacker folder')
    p.add_argument('--defenders', required=True,
                    help='comma-separated paths to defender folders')
    p.add_argument('--rounds', '-k', type=int, required=True)
    p.add_argument('--pulls-per-round', type=int, default=3)
    p.add_argument('--window', type=float, default=5.0)
    p.add_argument('--batch-size', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lam', type=float, default=0.3)
    p.add_argument('--out-dir', default='./run_output')
    return p.parse_args()


def run(args):
    defender_paths = [d.strip() for d in args.defenders.split(',') if d.strip()]
    log = RunLog(args.out_dir)

    topology = topo.load_topology_arg(args.topology)
    net, router, all_hosts, server_node = topo.build_net(topology)
    pcap_dir = os.path.join(args.out_dir, 'round_pcaps')
    os.makedirs(pcap_dir, exist_ok=True)
    calibration_path = get_calibration_path()

    try:
        attacker_hosts = [h for h in all_hosts if h.name != server_node.name]
        if args.batch_size >= len(attacker_hosts):
            raise ValueError('--batch-size must be less than the number of non-server hosts')
        server_ip = server_node.IP()

        if os.path.exists(topo.SERVER_SCRIPT):
            os.chmod(topo.SERVER_SCRIPT, 0o755)
            server_node.cmd(f'{topo.SERVER_SCRIPT} > /tmp/server.log 2>&1 &')
        else:
            topo.start_http_fallback(server_node, [80, 443, 8080])

        agent_set = load_attacker(args.attacker, seed=args.seed, lam=args.lam)
        defenders = load_defenders(defender_paths, seed=args.seed)

        round_id = 0

        # --- Round 0: defaults, no bandit learning, defender bootstrap ---
        print('\n=== Round 0 (base): default-rate traffic, defender bootstrap ===')
        round0_rows = []
        for class_name in topo.CLASSES:
            if class_name == 'NORMAL':
                continue
            params = agent_set.default(class_name)
            param_name, value = next(iter(params.items()))
            batch = attacker_hosts[:args.batch_size]
            rows = run_pull(calibration_path, pcap_dir, round_id, class_name,
                             param_name, value, batch, server_ip, args.window)
            round0_rows.extend(rows)
            round_id += 1
            log.write(round=0, phase='base', defender_name='', class_name=class_name,
                      arm_id='', param_name=param_name, value=value,
                      n_rows=len(rows), mean_evasion='')

        # Also generate a NORMAL baseline so defenders have a benign class to learn.
        normal_batch = attacker_hosts[:args.batch_size]
        normal_pcaps = topo.run_round(pcap_dir, round_id, 'NORMAL', 'normal',
                                       normal_batch, server_ip, args.window)
        for h in normal_batch:
            pcap_path = normal_pcaps[h.name]
            if os.path.exists(pcap_path) and os.path.getsize(pcap_path) > 24:
                rows = extract_features.extract(pcap_path, args.window, only_src={h.IP()})
                for row in rows:
                    row['label'] = 'NORMAL'
                round0_rows.extend(rows)
                os.remove(pcap_path)
        round_id += 1

        for name, defender in defenders.items():
            defender.on_new_generation(0)
            defender.train(round0_rows)
            defender.freeze()
            print(f'  [{name}] trained on round-0 dataset ({len(round0_rows)} rows)')

        # --- Rounds 1..K ---
        for k in range(1, args.rounds + 1):
            print(f'\n=== Round {k}/{args.rounds} ===')
            agent_set.notify_new_generation()

            # 1. Attacker phase: real pulls against each frozen defender
            round_train_rows = []
            for class_name in topo.CLASSES:
                if class_name == 'NORMAL':
                    continue
                for _ in range(args.pulls_per_round):
                    arm_id, params = agent_set.select(class_name)
                    param_name, value = next(iter(params.items()))
                    batch = attacker_hosts[:args.batch_size]
                    rows = run_pull(calibration_path, pcap_dir, round_id, class_name,
                                     param_name, value, batch, server_ip, args.window)
                    round_train_rows.extend(rows)
                    round_id += 1

                    # Reward: average evasion across every requested defender
                    # (if you want per-defender-specific bandits instead of
                    # one shared one, run this script once per defender).
                    evasions = []
                    for name, defender in defenders.items():
                        results = defender.evaluate(rows)
                        ev = mean_evasion(results, class_name)
                        evasions.append(ev)
                        log.write(round=k, phase='attack', defender_name=name,
                                  class_name=class_name, arm_id=arm_id,
                                  param_name=param_name, value=value,
                                  n_rows=len(rows), mean_evasion=ev)
                    mean_ev = sum(evasions) / len(evasions) if evasions else 0.0
                    agent_set.observe(class_name, arm_id, mean_ev)

            # 2. Evaluation phase: frozen policy, fresh seed, held-out traffic
            #    (not added to round_train_rows / defender training set)
            print(f'  [eval] held-out pass for round {k}')
            for class_name in topo.CLASSES:
                if class_name == 'NORMAL':
                    continue
                arm_id, params = agent_set.select(class_name)  # policy frozen: no observe() after this
                param_name, value = next(iter(params.items()))
                batch = attacker_hosts[:args.batch_size]
                rows = run_pull(calibration_path, pcap_dir, round_id, class_name,
                                 param_name, value, batch, server_ip, args.window)
                round_id += 1
                for name, defender in defenders.items():
                    results = defender.evaluate(rows)
                    ev = mean_evasion(results, class_name)
                    log.write(round=k, phase='eval', defender_name=name,
                              class_name=class_name, arm_id=arm_id,
                              param_name=param_name, value=value,
                              n_rows=len(rows), mean_evasion=ev)

            # 3. Defender phase: retrain on this round's attack traffic + replay buffer
            for name, defender in defenders.items():
                defender.on_new_generation(k)
                defender.train(round_train_rows)
                defender.freeze()
            print(f'  retrained {len(defenders)} defender(s) on {len(round_train_rows)} new rows')

        agent_set.summary()
        print(f'\nDone. Log at {log.path}')

    finally:
        import subprocess
        subprocess.run(['pkill', '-f', 'tcpdump'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(['pkill', '-f', 'traffic_gen.py'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            net.stop()
        except Exception as e:
            print(f'[cleanup] Mininet shutdown warning: {e}')


if __name__ == '__main__':
    run(parse_args())
