# %%
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import pandas as pd
from transformers import (
    DistilBertConfig,
    DistilBertModel,
    DistilBertForMaskedLM,
)
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from collections import deque
import pickle
import glob
import os

# %% [markdown]
# load model
# grab all variables

with open("P.pkl", "rb") as f:
    P = pickle.load(f)

with open("extras.pkl", "rb") as f:
    extras = pickle.load(f)

with open("downsampled.pkl", "rb") as f:
    downsampled = pickle.load(f)

cluster_id = extras['cluster_id']
centers_np = extras['centers_np']
state_map = extras['state_map']
trajectories = extras['trajectories']
museum_df = extras['museum_df']

# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# %%
PAD_ID = 0 #pads trajectories that are shorter than max length with 0s
CLS_ID = 1 #helps aggregate information by indicating start of sequence
SEP_ID = 2 #end of seq
MASK_ID = 3
OFFSET = 4
VOCAB_SIZE = 1356

# %%
config = DistilBertConfig(
    vocab_size=VOCAB_SIZE,        # 1352 + 4 special tokens
    max_position_embeddings=402,
)
model = DistilBertForMaskedLM(config)  # your same class definition as training

# %%
def load_checkpoint(model, load_path):
    """Loads a training state from a file and returns model, optimizer, epoch, and loss."""
    checkpoint = torch.load(load_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    # optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    print(f"Checkpoint loaded from {load_path}")
    return model, epoch, loss

# %%
model, start_epoch, loss = load_checkpoint(model, f'/home/irusu/museum2/minimal_distillbert/checkpoints/mlm_model_downsampled_w_re_clust_loss99_1.pt')

# %% [markdown]
# grab centroids 


# %%
def get_state_for_position(x, y, x_grid, y_grid, state_map):
    """
    Maps a continuous (x, y) position to its corresponding discrete state ID.
    Returns -1 if out of bounds or non-walkable.
    """
    dx = x_grid[0, 1] - x_grid[0, 0]
    dy = y_grid[1, 0] - y_grid[0, 0]

    col = int((x - x_grid[0, 0]) // dx)
    row = int((y - y_grid[0, 0]) // dy)

    if 0 <= row < state_map.shape[0] and 0 <= col < state_map.shape[1]:
        return state_map[row, col]
    return -1  # out of bounds or non-walkable


def map_trajectory_to_states(x_vals, y_vals, x_grid, y_grid, state_map):
    """
    Maps a full trajectory of (x_vals, y_vals) to a list of discrete state IDs.
    """
    return [get_state_for_position(x, y, x_grid, y_grid, state_map)
            for x, y in zip(x_vals, y_vals)]

# %%
# grab input sequence generated from policy:
def dynamic_downsampler(trajectory, max_len):
    n = len(trajectory)
    if n <= max_len:
        return [CLS_ID] + trajectory + [SEP_ID]

def add_pad(trajectory, max_len):
    return np.pad(
        trajectory,
        (0, max_len + 2 - len(trajectory)),
        constant_values=PAD_ID
    )
def make_tokens(states):
    tokens = torch.tensor(add_pad(dynamic_downsampler(states, 400), 400))
    attention_mask = torch.tensor(tokens != PAD_ID).long()
    return tokens, attention_mask



# %%
def tokens_to_xy(
    tokens,
    state_map,
    *,
    PAD_ID=0,
    CLS_ID=1,
    SEP_ID=2,
    MASK_ID=3,
    OFFSET = 4,
    drop_special=True,
    normalize=False,
):
    """
    Convert token IDs -> (x,y) using M = np.flipud(state_map).T convention.

    Returns:
      coords: (N, 2) array of (x,y) in the coordinate system of M
      keep_idx: indices of tokens kept (aligned with coords)
    """
     # --- normalize input to a python list of ints ---
    # torch scalar / numpy scalar
    if hasattr(tokens, "numel") and hasattr(tokens, "item"):
        # torch.Tensor
        if tokens.numel() == 1:
            tok_list = [int(tokens.item())]
        else:
            tok_list = [int(t) for t in tokens.detach().cpu().flatten().tolist()]
    elif np.isscalar(tokens):
        tok_list = [int(tokens)]
    else:
        tok_list = [int(t) for t in list(tokens)]

    specials = {PAD_ID, CLS_ID, SEP_ID}
    if MASK_ID is not None:
        specials.add(MASK_ID)

    # precompute once
    M = np.flipud(state_map).T
    
    coords = []
    keep_idx = []

    for i, tok in enumerate(tok_list):
        if drop_special and tok in specials:
            continue

        sid = tok - OFFSET
        if sid < 0:
            continue

        loc = np.where(M == sid)
        if loc[0].size == 0:
            continue  # sid not found

        x = float(loc[0][0])
        y = float(loc[1][0])

        coords.append((x, y))
        keep_idx.append(i)

    return np.asarray(coords, dtype=float), np.asarray(keep_idx, dtype=int)


# %%

def grab_C(sample, trajectories, clusters):
    "Grabs Cluster Centroid Nearest to sample trajectory ending in K."
    "Make sure input sample and trajectories have no padding or special tokens"
    
    W = len(sample)                 # total length including K
    K = int(sample[-1])            # last token of sample

    sample = np.asarray(sample)

    cluster_best_dists = []
    cluster_best_info = []

    cluster_id_tensor = torch.tensor(clusters)
    unique_clusters = torch.unique(cluster_id_tensor)

    for clust in unique_clusters:

        c_idx = torch.where(cluster_id_tensor == clust)[0]
        trajs = trajectories[c_idx]

        best_dist = np.inf
        best_info = None

        for t_i, traj_tokens in zip(c_idx.tolist(), trajs):

            traj_np = traj_tokens.detach().cpu().numpy()

            # find all positions of K
            pos = np.where(traj_np == K)[0]
            if pos.size == 0:
                # if there is no exact K match, find the closest K
                    # ignore padding etc. here if you need (see note below)
                diffs = np.abs(traj_np.astype(np.int64) - K)
                p_closest = int(np.argmin(diffs))
                pos = np.array([p_closest], dtype=np.int64)


            for p in pos:

                # number of tokens BEFORE K we can take
                left = min(W - 1, p)

                # template window: left tokens + K
                traj_win = traj_np[p - left : p + 1]

                # sample window aligned the same way
                samp_win = sample[-(left + 1):]

                # compute distance
                dist = np.linalg.norm(
                    traj_win.astype(float) - samp_win.astype(float)
                )

                if dist < best_dist:
                    best_dist = dist
                    best_info = (t_i, int(p), int(left))

        cluster_best_dists.append(best_dist)
        cluster_best_info.append(best_info)

    # if probablity needed 
    dists = torch.tensor(cluster_best_dists, dtype=torch.float32)
    cluster_probs = torch.softmax(-dists, dim=0)

    return cluster_probs



# %% [markdown]
# MaxEntIRL
# 

# %%
all_trajectories = torch.load('all_tokenized_trajectories.pt')
all_masks = torch.load('all_attention_masks.pt')




# %%
def make_demos(data, centroids, trajectories, clusters, memory = 20):
    """
    Build per-trace arrays of features:
      [tau = s_0, s_1, s_2]
      s = z + [CLS]
    CLS = centroid CLS

    Uses the grab CLS method from Ann
    """
    demos = []
    
    for i in range(len(data)):
        trace = data[i]
        T = len(trace)  # 'time' list length
        
        traj_demo = []
        #for each full list of states zs, grab the preceeding 
        for j in range(T):

            if j < memory -1: #check if there are 
                memory_sample = trace[:j+1] #take everything up to an including j
            # here use 
            else:
                memory_sample = trace[j - memory +1 :j+1]
            # print( memory_sample)
   
            probs = grab_C(np.array(memory_sample), trajectories, clusters)
            min_dist_idx = np.argmax(probs)
            CLS = centroids[min_dist_idx]
            feat = CLS
            traj_demo.append(feat)

        demos.append(np.array(traj_demo, dtype=float))

    return demos

# %%
demos = make_demos(downsampled, centers_np, trajectories, cluster_id, memory = 20)



### functions for my actual code ###

# inital_state_distribution 
def get_P_0(downsampled, trajectories, centroids, clusters, state_map):
    """Uses initial z of all downsampled trajectories all in z form, takes their first location and uses grab C to find the C component"""
    num_states = state_map.max() + 1
    zs = [i[0] for i in downsampled]
    unique_z, counts = np.unique(zs, return_counts=True)
    probs = counts / counts.sum()
    #probabilistic state selection
    z  = np.random.choice(unique_z, p = probs)
    C_s_probs = grab_C(np.array([z], dtype = np.int64), trajectories, clusters) 
    C_s_probs = C_s_probs.detach().cpu().numpy().astype(np.float64)
    C_s_probs /= C_s_probs.sum()
    C = np.random.choice(np.arange(len(centroids)), p = C_s_probs)

    state = C * num_states + z

    return state

def get_P_0_wmem(downsampled, trajectories, centroids, clusters, state_map, memory = 10):
    """Uses initial z of all downsampled trajectories all in z form, 
    walks a few steps through downsampled, takes the sample,
    uses sample to grab C and final z location to define starting state"""
    num_states = state_map.max() + 1
    samples = np.array([i[0: memory] for i in downsampled])
    print(samples.shape)
    unique, counts = np.unique(samples, axis=0, return_counts=True)
    probs = counts / counts.sum()
    #probabilistic state selection
    sample  = unique[np.random.choice(len(unique), p = probs)]
    print(sample)
    print(type(sample))
    print(sample.shape)
    z = sample[-1]
    C_s_probs = grab_C(sample, trajectories, clusters) 
    C_s_probs = C_s_probs.detach().cpu().numpy().astype(np.float64)
    C_s_probs /= C_s_probs.sum()
    C = np.random.choice(np.arange(len(centroids)), p = C_s_probs)

    state = C * num_states + z

    return state



def state_to_feature(state, state_map, centroids):
    """
    Accepts: state: s = (z, C), state = c * n_states + z
    Return feature vector feat = np.array[state + CLS ]for one state.
    """
    n_states = int(np.max(state_map)) + 1
    
    z = state % n_states
    C_id = state// n_states
    CLS = centroids[C_id] # full 
    # feat = np.hstack(([z], CLS))
    feat = CLS
    return np.array(feat, dtype=float)



def collect_expert_features(demos):
    """
    Demos is a list, of arrays shaped (T, len(state))
    Compute average feature expectations from expert trajectories."""

    traj_sums = [traj.sum(axis=0) for traj in demos]   # each is (D,)
    return np.mean(traj_sums, axis=0) 



# # -------------------------
def soft_value_iteration(P, rewards, gamma=0.99, eps=1e-2, max_iter = 10_000):
    """
    Compute the soft-optimal value function and policy under MaxEnt IRL.
    env: finite MDP with .P[state][action] -> [(prob, next_state, reward, done)]
    rewards: vector of shape (n_states,)
    """
    S, S2, A = P.shape
    assert S == S2
    assert rewards.shape == (S,)

    V = np.zeros(S, dtype=np.float64)

    for _ in range(max_iter):
        V_prev = V.copy()

        for s in range(S):
            q_vals = np.zeros(A, dtype=np.float64)

            for a in range(A):
                q = rewards[s]
                s_nexts = P[s, :, a]  # (S,)
                # expected next value
                q += gamma * np.sum(s_nexts * V_prev)
                q_vals[a] = q

            V[s] = logsumexp(q_vals)

        if np.max(np.abs(V - V_prev)) < eps:
            break

    policy = np.zeros((S, A), dtype=np.float64)
    for s in range(S):
        q_vals = np.zeros(A, dtype=np.float64)
        for a in range(A):
            q_vals[a] = rewards[s] + gamma * np.sum(P[s, :, a] * V)

        policy[s] = np.exp(q_vals - logsumexp(q_vals))  # stable softmax

    return V, policy



def soft_value_iteration_sparse(next_idx, next_prob, rewards, gamma=0.99, eps=1e-2, max_iter=5_000):
    S = len(next_idx)
    A = len(next_idx[0])
    V = np.zeros(S, dtype=np.float64)

    for i in range(max_iter):
        V_prev = V.copy()

        for s in range(S):
            # print(s, "state")
            q_vals = np.empty(A, dtype=np.float64)
            r = rewards[s]

            for a in range(A):
                idx = next_idx[s][a]
                pr  = next_prob[s][a]
                if idx.size == 0:
                    q_vals[a] = r  # no transitions learned
                else:
                    q_vals[a] = r + gamma * np.dot(pr, V_prev[idx])
            V[s] = logsumexp(q_vals)
        
        if np.max(np.abs(V - V_prev)) < eps:
            print("converged on iteration:", i)
            break
    else:
        print("did not converge on V")

    policy = np.zeros((S, A), dtype=np.float64)
    for s in range(S):
        q_vals = np.empty(A, dtype=np.float64)
        r = rewards[s]
        for a in range(A):
            idx = next_idx[s][a]
            pr  = next_prob[s][a]
            q_vals[a] = r if idx.size == 0 else r + gamma * np.dot(pr, V[idx])
        policy[s] = np.exp(q_vals - logsumexp(q_vals))
        #### de bug ####
        if (not np.isfinite(policy[s]).all()) or (policy[s] < 0).any() or (abs(policy[s].sum() - 1.0) > 1e-6):
            print("BAD policy row at state", s)
            print("q_vals:", q_vals)
            print("policy[s]:", policy[s])
            print("sum:", policy[s].sum(), "min/max:", policy[s].min(), policy[s].max())
            print("V[s]:", V[s], "rewards[s]:", rewards[s])
            raise ValueError("policy row invalid")

    return V, policy



# -------------------------
# Compute feature expectations under policy
# -------------------------

def compute_policy_feature_expectations(P, policy, state_to_feature, state_map, centroids, downsampled, trajectories, clusters, n_rollouts=200, horizon=400):
    """current changes: horizon is len of model context window and traj lengths
      the n_rollouts for each epoch is around the size of demos
    Need to """
    feats = []
    n_actions = policy.shape[1]
    S, S2, A = P.shape
    for _ in range(n_rollouts):
        # make a list of choices for starting position ( anything in the entrance or exit)
        s = get_P_0_wmem(downsampled, trajectories, centroids, clusters, state_map, memory = 10)
        fsum = np.zeros_like(state_to_feature(s, state_map, centroids))  # t = 0

        for t in range(horizon):
            # add features for current state
            fsum += state_to_feature(s, state_map, centroids)


            row = policy[s]
            if (not np.isfinite(row).all()) or (row < 0).any() or (abs(row.sum() - 1.0) > 1e-6):
                print("BAD policy row at state", s)
                print("policy[s] =", row)
                print("sum =", row.sum(), "min/max =", row.min(), row.max())
                raise ValueError("bad policy row")
            # sample action from policy
            a = np.random.choice(n_actions, p=policy[s])
            next_s_probs = P[s, :, a] # array of probabilities one for each corresponding next state
            # sample next state from P
            next_states = np.arange(S2)
            if next_s_probs.sum() == 0:
                # no valid transition defined → stay put
                s = s
            else:
                s = np.random.choice(next_states, p=next_s_probs)

        feats.append(fsum)

    return np.mean(feats, axis=0)


def compress_P(P, tol=0.0):
    """
    Convert dense transition tensor P (S,S,A) into sparse per-(s,a) lists.

    Returns
    -------
    next_idx  : list of length S, each is list length A of np.ndarray (k,)
               indices of next states with nonzero prob
    next_prob : same structure, probabilities aligned with next_idx
    """
    S, S2, A = P.shape
    assert S == S2

    next_idx = [[None] * A for _ in range(S)]
    next_prob = [[None] * A for _ in range(S)]

    for s in range(S):
        for a in range(A):
            row = P[s, :, a]  # shape (S,)

            if tol > 0:
                idx = np.flatnonzero(row > tol)
            else:
                idx = np.flatnonzero(row)  # nonzeros

            next_idx[s][a] = idx.astype(np.int32, copy=False)
            next_prob[s][a] = row[idx].astype(np.float64, copy=False)

    return next_idx, next_prob

def maxent_irl(P, demos, state_map, centroids, clusters, lr=0.1, n_iters=50, gamma=0.99):
    """
    Maximum Entropy IRL training loop.

    Parameters
    ----------
    P : dict
        Transition model: P[s][s'][a]
    demos : list of trajectories, each (s_0, s_1, s_2, ...,  s_k)
    state_map : np.ndarray
        State map (height, width) with state IDs.
    state_to_feature : function
        Function mapping (state) scalar -> feature vector [z, CLS]
    n_iters : int
        Number of gradient iterations.
    gamma : float
        Discount factor for value iteration.

    Returns
    -------
    theta : np.ndarray
        Learned reward weights.
    rewards : np.ndarray
        Final reward function over states.
    policy : np.ndarray
        Final policy (n_states × n_actions).
    """

    # --- Step 1: Expert feature expectations ---

    expert_mu = collect_expert_features(demos)

    S, S2, A = P.shape
    n_states = S
    n_features = len(state_to_feature(0, state_map, centroids))
    theta = np.random.randn(n_features)

    next_idx, next_prob = compress_P(P, tol=0.0)

    print("P finite?", np.isfinite(P).all())
    # if that prints False:
    print("P nan count:", np.isnan(P).sum(), "inf count:", np.isinf(P).sum())


    mu_policies = []
    policies = []
    

    # --- Step 2: IRL loop ---
    for it in range(n_iters):
        # Compute reward for each state
        rewards = np.zeros(n_states)
        for s in range(n_states):
            feats = state_to_feature(s, state_map, centroids)
            rewards[s] = np.dot(theta, feats) #currently doesn't take time into account
            

        # Soft value iteration → policy
        print( "starting svp")
        V, policy = soft_value_iteration_sparse(next_idx, next_prob, rewards)
        policies.append(policy)


        row_sums = policy.sum(axis=1)
        
        # Policy feature expectations
        print("starting compute policy feature expectations")
        mu_pi = compute_policy_feature_expectations(P, policy, state_to_feature, state_map, centroids, downsampled, trajectories, clusters, n_rollouts=100, horizon=400)
        mu_policies.append(mu_pi)
        # Gradient update
        grad = expert_mu - mu_pi
        theta += lr * grad

        print("expert_mu:", expert_mu[:5])
        print("mu_pi:", mu_pi[:5])
        print(f"Iter {it}: ||grad||={np.linalg.norm(grad):.3f}")

    return theta, rewards, policy, expert_mu, mu_policies, policies



# %%
theta, rewards, policy, expert_mu, mu_policies, policies = maxent_irl(P, demos, state_map, centers_np, cluster_id, lr=0.01, n_iters=100, gamma=0.99 )

# %% [markdown]
# # Analyze Run

# %%
# SAVE
save_dict0 = {
    "theta": theta,
    "rewards": rewards,
    "policy": policy,
    "expert_mu":expert_mu,
    "expert_policies": mu_policies,
    
}

with open("maxbert_troubleshoot1.pkl", "wb") as f:
    pickle.dump(save_dict0, f, protocol=pickle.HIGHEST_PROTOCOL)




