"""
eval_scores.py - per-round evaluation scores for defenders.

Takes the list of result dicts from defender.evaluate() (the shape defined
in defender_contract.py) and computes accuracy, per-class precision and
recall, macro-F1, false-positive rate and mean evasion. Scores are per
flow row.

Place next to start_sim.py (it is imported from there).
"""

import csv
import os

LABELS = ['NORMAL', 'PORT_SCAN', 'DOS_SYN_FLOOD', 'DNS_EXFILTRATION']
ATTACKS = LABELS[1:]


def score_results(results):
    """Return a dict of metrics, or None if `results` is empty.

    recall[c]    fraction of true-c flows predicted as c (None if no c flows)
    precision[c] fraction of predicted-c flows that were truly c (None if none predicted)
    fpr          fraction of NORMAL flows flagged as an attack (None if no NORMAL flows)
    evasion      fraction of attack flows NOT predicted as their true class
    macro_f1     mean F1 over classes that appear in the ground truth
    """
    n = len(results)
    if n == 0:
        return None

    recall, precision, f1s = {}, {}, []
    for c in LABELS:
        tp = sum(1 for r in results if r['true_label'] == c and r['predicted_label'] == c)
        fn = sum(1 for r in results if r['true_label'] == c and r['predicted_label'] != c)
        fp = sum(1 for r in results if r['true_label'] != c and r['predicted_label'] == c)
        support = tp + fn
        recall[c] = tp / support if support else None
        precision[c] = tp / (tp + fp) if (tp + fp) else None
        if support:
            p, rc = precision[c] or 0.0, recall[c]
            f1s.append(2 * p * rc / (p + rc) if (p + rc) else 0.0)

    normal = [r for r in results if r['true_label'] == 'NORMAL']
    attacks = [r for r in results if r['true_label'] != 'NORMAL']

    return {
        'n': n,
        'accuracy': sum(1 for r in results if r['true_label'] == r['predicted_label']) / n,
        'macro_f1': sum(f1s) / len(f1s) if f1s else 0.0,
        'fpr': (sum(1 for r in normal if r['predicted_label'] != 'NORMAL') / len(normal)
                if normal else None),
        'evasion': (sum(1 for r in attacks if r['evaded']) / len(attacks)
                    if attacks else None),
        'recall': recall,
        'precision': precision,
    }


def _fmt(x):
    return 'n/a' if x is None else f'{x:.2f}'


def format_scores(s):
    short = {'PORT_SCAN': 'scan', 'DOS_SYN_FLOOD': 'flood', 'DNS_EXFILTRATION': 'dns'}
    recalls = ' '.join(f'{short[c]}={_fmt(s["recall"][c])}' for c in ATTACKS)
    return (f'acc={_fmt(s["accuracy"])} macroF1={_fmt(s["macro_f1"])} '
            f'FPR={_fmt(s["fpr"])} evasion={_fmt(s["evasion"])} '
            f'| recall: {recalls} | n={s["n"]}')


def format_table(history):
    """history: list of (round_id, defender_name, scores_dict) -> text table."""
    lines = [f'  {"round":>5}  {"defender":<14}{"acc":>6}{"macroF1":>9}{"FPR":>6}{"evasion":>9}'
             f'{"scan":>7}{"flood":>7}{"dns":>6}']
    for round_id, name, s in history:
        r = s['recall']
        lines.append(
            f'  {round_id:>5}  {name:<14}{_fmt(s["accuracy"]):>6}{_fmt(s["macro_f1"]):>9}'
            f'{_fmt(s["fpr"]):>6}{_fmt(s["evasion"]):>9}'
            f'{_fmt(r["PORT_SCAN"]):>7}{_fmt(r["DOS_SYN_FLOOD"]):>7}{_fmt(r["DNS_EXFILTRATION"]):>6}')
    lines.append('  (scan/flood/dns columns = per-class recall; FPR = NORMAL flows flagged as attacks)')
    return '\n'.join(lines)


class ScoreLog:
    """Writes one row per (round, defender) to <out_dir>/eval_scores.csv.
    The file is recreated on every run."""

    def __init__(self, out_dir, filename='eval_scores.csv'):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, filename)
        self.fields = (['round', 'defender', 'n_flows', 'accuracy', 'macro_f1',
                        'false_positive_rate', 'mean_evasion']
                       + [f'recall_{c}' for c in LABELS]
                       + [f'precision_{c}' for c in LABELS])
        with open(self.path, 'w', newline='') as f:
            csv.DictWriter(f, self.fields).writeheader()

    def write(self, round_id, defender_name, s):
        if s is None:
            return
        row = {'round': round_id, 'defender': defender_name, 'n_flows': s['n'],
               'accuracy': round(s['accuracy'], 4), 'macro_f1': round(s['macro_f1'], 4),
               'false_positive_rate': '' if s['fpr'] is None else round(s['fpr'], 4),
               'mean_evasion': '' if s['evasion'] is None else round(s['evasion'], 4)}
        for c in LABELS:
            row[f'recall_{c}'] = '' if s['recall'][c] is None else round(s['recall'][c], 4)
            row[f'precision_{c}'] = '' if s['precision'][c] is None else round(s['precision'][c], 4)
        with open(self.path, 'a', newline='') as f:
            csv.DictWriter(f, self.fields).writerow(row)