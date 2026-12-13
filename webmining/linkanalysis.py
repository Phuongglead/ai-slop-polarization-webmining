"""Link analysis on the user interaction graph (Lecture 5).

Graph: one node per account (lower-cased). A directed edge u -> v with weight w means
u replied to v's tweets / @-mentioned v in the body w times up to the snapshot date.
"""
import numpy as np
import networkx as nx
import scipy.sparse as sp

from . import config


def build_graph(con, as_of: str) -> nx.DiGraph:
    end = f"{as_of}T23:59:59Z"
    G = nx.DiGraph()
    for u, v, w in con.execute("""
            SELECT lower(t.author), lower(p.author), COUNT(*)
            FROM tweets t JOIN tweets p ON p.tweet_id = t.parent_tweet_id
            WHERE t.created_at <= ? GROUP BY 1, 2""", (end,)):
        if u != v:
            G.add_edge(u, v, weight=float(w), reply=int(w), mention=0)
    for u, v, w in con.execute("""
            SELECT lower(t.author), m.mentioned, COUNT(*)
            FROM mentions m JOIN tweets t ON t.tweet_id = m.tweet_id
            WHERE t.created_at <= ? GROUP BY 1, 2""", (end,)):
        if u == v:
            continue
        if G.has_edge(u, v):
            G[u][v]["weight"] += w
            G[u][v]["mention"] = int(w)
        else:
            G.add_edge(u, v, weight=float(w), reply=0, mention=int(w))
    # isolated authors (e.g. influencers with no replies yet) still matter for counts
    for (a,) in con.execute("SELECT DISTINCT lower(author) FROM tweets WHERE created_at <= ?", (end,)):
        G.add_node(a)
    return G


def _adjacency(G):
    nodes = list(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    rows, cols, vals = [], [], []
    for u, v, d in G.edges(data=True):
        rows.append(idx[u]); cols.append(idx[v]); vals.append(d.get("weight", 1.0))
    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(nodes), len(nodes)))
    return nodes, A


def pagerank(G, d=config.PAGERANK_DAMPING, tol=1e-10, max_iter=200):
    """Power iteration of PR(i) = (1-d)/N + d * sum_{j->i} PR(j) * w_ji / W_j.
    Dangling nodes (no out-links, e.g. influencers who never reply) spread their rank uniformly.
    Returns ({node: score}, iterations, [L1 change per iteration])."""
    nodes, A = _adjacency(G)
    n = len(nodes)
    out_w = np.asarray(A.sum(axis=1)).ravel()
    dangling = out_w == 0
    inv = np.zeros(n); inv[~dangling] = 1.0 / out_w[~dangling]
    P_T = (sp.diags(inv) @ A).T.tocsr()       # column-stochastic transition matrix
    pr = np.full(n, 1.0 / n)
    deltas = []
    for it in range(1, max_iter + 1):
        new = (1 - d) / n + d * (P_T @ pr + pr[dangling].sum() / n)
        delta = np.abs(new - pr).sum()
        deltas.append(float(delta))
        pr = new
        if delta < tol:
            break
    return dict(zip(nodes, pr)), it, deltas


def hits(G, tol=1e-10, max_iter=500):
    """Kleinberg's HITS: authority a = A^T h, hub h = A a, normalised every step.
    Scores are normalised to sum to 1 (same convention as networkx)."""
    nodes, A = _adjacency(G)
    h = np.ones(len(nodes)) / len(nodes)
    for it in range(1, max_iter + 1):
        a = A.T @ h
        a /= a.sum() or 1
        h_new = A @ a
        h_new /= h_new.sum() or 1
        if np.abs(h_new - h).sum() < tol:
            h = h_new
            break
        h = h_new
    return dict(zip(nodes, h)), dict(zip(nodes, a)), it


def compare_with_networkx(G, pr, hub, auth):
    """Sanity check of the hand-written algorithms against networkx."""
    out = {}
    nx_pr = nx.pagerank(G, alpha=config.PAGERANK_DAMPING, weight="weight", tol=1e-12, max_iter=500)
    out["pagerank_max_abs_diff"] = max(abs(pr[n] - nx_pr[n]) for n in G)
    try:
        nx_h, nx_a = nx.hits(G, max_iter=1000, tol=1e-10)
        out["hub_max_abs_diff"] = max(abs(hub[n] - nx_h[n]) for n in G)
        out["authority_max_abs_diff"] = max(abs(auth[n] - nx_a[n]) for n in G)
    except Exception as e:  # nx.hits ignores weights and may not converge on huge graphs
        out["hits_error"] = str(e)
    return out


def communities(G, seed=42):
    """Louvain modularity maximisation on the undirected, weighted graph."""
    U = G.to_undirected()
    comms = nx.community.louvain_communities(U, weight="weight", seed=seed)
    comms = sorted(comms, key=len, reverse=True)
    membership = {n: i for i, c in enumerate(comms) for n in c}
    q = nx.community.modularity(U, comms, weight="weight")
    return membership, comms, q


def betweenness(G, k=100, seed=42):
    """Sampled betweenness (Brandes with k pivots) on the undirected graph."""
    U = G.to_undirected()
    k = min(k, U.number_of_nodes())
    return nx.betweenness_centrality(U, k=k, seed=seed, normalized=True)


def propagate(G, prior: dict, alpha=0.5, iters=20, exclude=()):
    """Graph smoothing of the AI score (cf. Lecture 6 'graph optimisation' for tweets):
    s = alpha * own_score + (1 - alpha) * weighted mean of neighbours' s.
    Nodes without a score start from the global mean. Influencer hubs are excluded so they
    do not average everyone together."""
    U = G.to_undirected()
    U.remove_nodes_from([n for n in exclude if n in U])
    nodes, A = _adjacency(U)
    known = np.array([n in prior for n in nodes])
    mean = float(np.mean(list(prior.values()))) if prior else 0.5
    s0 = np.array([prior.get(n, mean) for n in nodes])
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv = np.where(deg > 0, 1.0 / np.maximum(deg, 1e-12), 0.0)
    W = sp.diags(inv) @ A
    s = s0.copy()
    for _ in range(iters):
        neigh = W @ s
        s = np.where(deg > 0, alpha * s0 + (1 - alpha) * neigh, s0)
    s = np.where(known | (deg > 0), s, np.nan)
    return dict(zip(nodes, s))
