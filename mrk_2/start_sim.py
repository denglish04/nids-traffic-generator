#!/usr/bin/env python3
"""
start_sim.py - The engine. Spins up a network, runs attacker traffic
through it, extracts flow features, trains/evaluates defenders, and feeds
scores back to the attacker - repeated for K rounds.

Round 0 (base):
  1. Spin up the network.
  2. Run every class's attacker at its DEFAULT parameters (no learning
     yet) -> dataset_0, labeled (plus a NORMAL baseline).
  3. Every requested defender trains on dataset_0 and freezes -> gen 0.
  4. Each defender is scored on dataset_0 (baseline, before any attacker
     learning starts).

Round k = 1..K (inductive):
  1. Attacker phase:  defender frozen from round k-1. For
                       --pulls-per-round pulls per class, the attacker
                       selects an arm, that arm's traffic is generated
                       for real, extracted, and scored against the
                       frozen defender; reward flows back via
                       agent_set.observe().
  2. Evaluation:      attacker frozen (no further observe() calls),
                       fresh traffic generated, plus a held-out NORMAL
                       pull. Every defender is scored on it (accuracy,
                       per-class recall/precision, macro-F1, false-
                       positive rate, evasion), printed and written to
                       <out-dir>/eval_scores.csv. Not used for training.
  3. Defender phase:  round k's attacker-phase traffic (labeled) is
                       passed to the defender's train() call, which
                       retrains and freezes -> gen k.

Usage (Linux only, needs root for Mininet):
  sudo env PATH="$PWD/.venv/bin:$PATH" .venv/bin/python start_sim.py \\
      --topology "4x25" \\
      --attacker attackers/epsilon_greedy \\
      --defenders defenders/rule_based/NIDS,defenders/ml_based/randomforest \\
      --rounds 10 --pulls-per-round 3 --window 5 --seed 42 \\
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
import extract_flows  # noqa: E402

DEFENDERS_SHARED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     'defenders', '_shared')
sys.path.insert(0, DEFENDERS_SHARED_DIR)
from defender_contract import mean_evasion  # noqa: E402

from eval_scores import ScoreLog, score_results, format_scores, format_table  # noqa: E402


# --------------------------------------------------------------------------
# Dynamic loading of attacker / defender folders by path
# --------------------------------------------------------------------------

def _load_module(folder_path, filename='start.py'):
    file_path = os.path.join(folder_path, filename)
    stem = os.path.splitext(filename)[0]
    module_name = os.path.basename(os.path.normpath(folder_path)) + '_' + stem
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
    the traffic generator."""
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
    than hardcoding the filename a second time."""
    tg = _load_module(TOPOLOGY_DIR, filename='traffic_gen.py')
    return tg.CALIBRATION_PATH


# --------------------------------------------------------------------------
# Optional per-pull debug dump (--debug-pulls): achieved rate / ports / SYN
# fraction per (source, window), to compare against the requested value.
# --------------------------------------------------------------------------

def write_pull_debug(path, class_name, param_name, value, rows):
    import collections
    groups = collections.defaultdict(
        lambda: {'pk': 0, 'ports': set(), 'syn': 0, 'flows': 0, 'ws': 1.0})
    for r in rows:
        s = groups[(r['src_ip'], r['window_id'])]
        s['pk'] += r['fwd_packets']
        s['ports'].add(r['dst_port'])
        s['flows'] += 1
        s['syn'] += int(r['is_tcp'] and r['syn_count'] > 0 and r['ack_count'] == 0)
        s['ws'] = r['window_s']

    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['class', 'param', 'value', 'src', 'window', 'window_s',
                        'pps', 'ports', 'flows', 'syn_only_frac'])
        for (src, wid), s in groups.items():
            w.writerow([class_name, param_name, value, src, wid, round(s['ws'], 2),
                        round(s['pk'] / s['ws'], 1), len(s['ports']), s['flows'],
                        round(s['syn'] / s['flows'], 2)])


# --------------------------------------------------------------------------
# One pull: generate real traffic for (class_name, value), extract flows
# --------------------------------------------------------------------------

def run_pull(calibration_path, pcap_dir, round_id, class_name, param_name, value,
             attacker_hosts, server_ip, window, debug_path=None):
    mode = topo.CLASSES[class_name]
    write_active_params(calibration_path, class_name, param_name, value)

    pcaps = topo.run_round(pcap_dir, round_id, class_name, mode,
                            attacker_hosts, server_ip, window)

    rows = []
    for h in attacker_hosts:
        pcap_path = pcaps[h.name]
        if not os.path.exists(pcap_path) or os.path.getsize(pcap_path) <= 24:
            continue
        rows.extend(extract_flows.extract(pcap_path, window, only_src={h.IP()}))
        if os.path.exists(pcap_path):
            os.remove(pcap_path)

    if debug_path:
        write_pull_debug(debug_path, class_name, param_name, value, rows)

    for row in rows:
        row['label'] = class_name
    return rows


def run_normal_pull(pcap_dir, round_id, hosts, server_ip, window):
    """Benign traffic pull, labeled NORMAL (no attacker parameter involved)."""
    pcaps = topo.run_round(pcap_dir, round_id, 'NORMAL', 'normal',
                            hosts, server_ip, window)
    rows = []
    for h in hosts:
        pcap_path = pcaps[h.name]
        if os.path.exists(pcap_path) and os.path.getsize(pcap_path) > 24:
            rows.extend(extract_flows.extract(pcap_path, window, only_src={h.IP()}))
        if os.path.exists(pcap_path):
            os.remove(pcap_path)
    for row in rows:
        row['label'] = 'NORMAL'
    return rows


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------

class RunLog:
    """Appends to round_log.csv. NOTE: the file accumulates across runs;
    delete it (or use a new --out-dir) to analyse a single run."""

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
    p.add_argument('--debug-pulls', action='store_true',
                    help='write <out-dir>/pull_debug.csv (achieved pps / ports / '
                         'SYN-only fraction per source-window)')
    return p.parse_args()


def run(args):
    defender_paths = [d.strip() for d in args.defenders.split(',') if d.strip()]
    log = RunLog(args.out_dir)
    scores = ScoreLog(args.out_dir)          # eval_scores.csv, recreated each run
    score_history = []                       # (round, defender, scores) for the summary

    debug_path = None
    if args.debug_pulls:
        debug_path = os.path.join(args.out_dir, 'pull_debug.csv')
        if os.path.exists(debug_path):
            os.remove(debug_path)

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
                             param_name, value, batch, server_ip, args.window,
                             debug_path=debug_path)
            round0_rows.extend(rows)
            round_id += 1
            log.write(round=0, phase='base', defender_name='', class_name=class_name,
                      arm_id='', param_name=param_name, value=value,
                      n_rows=len(rows), mean_evasion='')

        # Also generate a NORMAL baseline so defenders have a benign class to learn.
        round0_rows.extend(run_normal_pull(pcap_dir, round_id,
                                            attacker_hosts[:args.batch_size],
                                            server_ip, args.window))
        round_id += 1

        for name, defender in defenders.items():
            defender.on_new_generation(0)
            defender.train(round0_rows)
            defender.freeze()
            print(f'  [{name}] trained on round-0 dataset ({len(round0_rows)} rows)')
            s = score_results(defender.evaluate(round0_rows))
            if s:
                scores.write(0, name, s)
                score_history.append((0, name, s))
                print(f'  [{name}] round 0 baseline (train set): {format_scores(s)}')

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
                                     param_name, value, batch, server_ip, args.window,
                                     debug_path=debug_path)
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

            # 2. Evaluation phase: frozen policy, fresh traffic, held-out
            #    (not added to round_train_rows / defender training set)
            print(f'  [eval] held-out pass for round {k}')
            eval_results = {name: [] for name in defenders}
            for class_name in topo.CLASSES:
                if class_name == 'NORMAL':
                    continue
                arm_id, params = agent_set.select(class_name)  # policy frozen: no observe() after this
                param_name, value = next(iter(params.items()))
                batch = attacker_hosts[:args.batch_size]
                rows = run_pull(calibration_path, pcap_dir, round_id, class_name,
                                 param_name, value, batch, server_ip, args.window,
                                 debug_path=debug_path)
                round_id += 1
                for name, defender in defenders.items():
                    results = defender.evaluate(rows)
                    eval_results[name].extend(results)
                    ev = mean_evasion(results, class_name)
                    log.write(round=k, phase='eval', defender_name=name,
                              class_name=class_name, arm_id=arm_id,
                              param_name=param_name, value=value,
                              n_rows=len(rows), mean_evasion=ev)

            # Held-out benign traffic, so precision / FPR / F1 are meaningful.
            normal_rows = run_normal_pull(pcap_dir, round_id,
                                           attacker_hosts[:args.batch_size],
                                           server_ip, args.window)
            round_id += 1
            for name, defender in defenders.items():
                eval_results[name].extend(defender.evaluate(normal_rows))
                s = score_results(eval_results[name])
                if s:
                    scores.write(k, name, s)
                    score_history.append((k, name, s))
                    print(f'  [{name}] round {k} eval: {format_scores(s)}')

            # 3. Defender phase: retrain on this round's attack traffic + replay buffer
            for name, defender in defenders.items():
                defender.on_new_generation(k)
                defender.train(round_train_rows)
                defender.freeze()
            print(f'  retrained {len(defenders)} defender(s) on {len(round_train_rows)} new rows')

        agent_set.summary()
        if score_history:
            print('\nEvaluation summary (round 0 = baseline on training data, '
                  'rounds 1+ = held-out):')
            print(format_table(score_history))
        print(f'\nDone. Logs: {log.path}, {scores.path}')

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