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
