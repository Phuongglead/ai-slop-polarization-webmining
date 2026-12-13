"""Experiments for the report (run on demand, not daily).

    python -m webmining.analysis [--as-of YYYY-MM-DD]

Writes data-ai-slop-detector/analysis/results.json and figures (*.png).
"""
import argparse
import json
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_validate  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from . import config, linkanalysis as la, opinion, privacy, snapshot, storage  # noqa: E402

OUT = config.ANALYSIS_DIR


def _fig(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


# --------------------------------------------------------------------------- 1. ranking

def exp_ranking(G, users):
    res = {"convergence": {}}
    plt.figure(figsize=(5, 3.2))
    for d in (0.5, 0.7, 0.85, 0.95):
        _, iters, deltas = la.pagerank(G, d=d)
        res["convergence"][str(d)] = iters
        plt.semilogy(deltas, label=f"d={d} ({iters} it)")
    plt.xlabel("iteration"); plt.ylabel("L1 change"); plt.legend(); plt.title("PageRank convergence")
    _fig("pagerank_convergence.png")

    pr, _, _ = la.pagerank(G)
    hub, auth, hits_iters = la.hits(G)
    res["vs_networkx"] = la.compare_with_networkx(G, pr, hub, auth)
    res["hits_iterations"] = hits_iters

    u = users[users.is_influencer == 0]
    scored = u[u.n_scored >= config.MIN_USER_COMMENTS]
    rho = stats.spearmanr(scored.pagerank, scored.ai_mean)
    res["spearman_pagerank_vs_ai_mean"] = {"rho": rho.statistic, "p": rho.pvalue, "n": len(scored)}
    top_hubs = scored.nlargest(100, "hub")
    res["ai_label_rate"] = {"all_labelled_users": float(scored.ai_label.mean()),
                            "top100_hubs": float(top_hubs.ai_label.mean()),
                            "top100_pagerank": float(scored.nlargest(100, "pagerank").ai_label.mean())}
    cols = ["pagerank", "authority", "n_scored", "ai_mean"]
    res["top_pagerank"] = users.nlargest(10, "pagerank")[cols].round(5).reset_index().to_dict("records")
    hubs = top_hubs.head(10)[["hub", "n_scored", "ai_mean"]].round(5).reset_index()
    hubs["user"] = hubs["user"].map(privacy.pseudonym)  # ordinary accounts are not named in reports
    res["top_hubs_commenters"] = hubs.to_dict("records")
    return res


# --------------------------------------------------------------------------- 2. communities

def exp_communities(G, users, n_perm=1000, seed=42):
    membership, comms, Q = la.communities(G)
    lab = users.ai_label.dropna()
    lab = lab[users.loc[lab.index, "is_influencer"] == 0]
    comm = lab.index.map(membership)
    df = pd.DataFrame({"c": comm, "y": lab.values}).dropna()
    big = df.groupby("c").filter(lambda g: len(g) >= 20)
    observed = big.groupby("c").y.mean()
    rng = np.random.default_rng(seed)
    null_std = []
    y = big.y.values
    for _ in range(n_perm):
        null_std.append(pd.Series(rng.permutation(y)).groupby(big.c.values).mean().std())
    table = pd.crosstab(big.c, big.y)
    chi2, p, dof, _ = stats.chi2_contingency(table)

    plt.figure(figsize=(5, 3.2))
    plt.hist(null_std, bins=40, color="#999", label="shuffled labels")
    plt.axvline(observed.std(), color="#c0392b", lw=2, label=f"observed ({observed.std():.3f})")
    plt.xlabel("std of AI-account share across communities"); plt.ylabel("count"); plt.legend()
    plt.title("Are AI accounts concentrated in communities?")
    _fig("community_ai_concentration.png")

    res = {"n_communities": len(comms), "modularity": Q,
           "sizes_top10": [len(c) for c in comms[:10]],
           "communities_with_20plus_labelled": int(observed.size),
           "ai_share_range": [float(observed.min()), float(observed.max())],
           "observed_std": float(observed.std()),
           "null_std_mean": float(np.mean(null_std)), "null_std_p95": float(np.percentile(null_std, 95)),
           "perm_p": float(np.mean(np.array(null_std) >= observed.std())),
           "chi2": float(chi2), "chi2_dof": int(dof), "chi2_p": float(p)}
    res["girvan_newman_vs_louvain"] = girvan_newman_demo(G)
    return res


def girvan_newman_demo(G, max_nodes=250):
    """Girvan-Newman is O(m^2 n); compare it with Louvain on the densest small core."""
    U = G.to_undirected()
    U.remove_edges_from(nx.selfloop_edges(U))
    k = max(nx.core_number(U).values())
    while k > 1:
        core = nx.k_core(U, k)
        big = max(nx.connected_components(core), key=len)
        if len(big) >= 60:
            break
        k -= 1
    sub = U.subgraph(sorted(big, key=U.degree, reverse=True)[:max_nodes]).copy()
    sub = sub.subgraph(max(nx.connected_components(sub), key=len)).copy()
    t = time.time()
    best_q, best_k, levels = -1, 0, 0
    for part in nx.community.girvan_newman(sub):
        levels += 1
        q = nx.community.modularity(sub, part)
        if q > best_q:
            best_q, best_k = q, len(part)
        if levels >= 40:
            break
    gn_time = time.time() - t
    t = time.time()
    lv = nx.community.louvain_communities(sub, seed=42)
    lv_time = time.time() - t
    return {"subgraph": f"{k}-core, {sub.number_of_nodes()} nodes, {sub.number_of_edges()} edges",
            "girvan_newman": {"best_modularity": best_q, "n_communities": best_k,
                              "levels_explored": levels, "seconds": round(gn_time, 2)},
            "louvain": {"modularity": nx.community.modularity(sub, lv), "n_communities": len(lv),
                        "seconds": round(lv_time, 3)}}


# --------------------------------------------------------------------------- 3. homophily

def exp_homophily(G, users, seed=42):
    infl = set(users.index[users.is_influencer == 1])
    lab = users.ai_label.dropna()
    lab = lab[~lab.index.isin(infl)]
    U = G.to_undirected()
    U.remove_nodes_from([n for n in infl if n in U])
    H = U.subgraph(lab.index).copy()
    nx.set_node_attributes(H, lab.astype(int).to_dict(), "ai")
    assort = nx.attribute_assortativity_coefficient(H, "ai") if H.number_of_edges() else float("nan")

    # neighbour vote: predict a user's label from the mean AI score of its (non-influencer) neighbours
    ai_mean = users.ai_mean
    ys, preds = [], []
    for u, y in lab.items():
        if u not in U:
            continue
        nb = [ai_mean[v] for v in U.neighbors(u) if v in ai_mean.index and not np.isnan(ai_mean[v])]
        if nb:
            ys.append(y); preds.append(np.mean(nb))
    auc_nb = roc_auc_score(ys, preds) if len(set(ys)) > 1 else float("nan")

    # label propagation with 20 % of the labelled users hidden
    prior_all = users.loc[(users.n_scored > 0) & ~users.index.isin(infl), "ai_mean"]
    rng = random.Random(seed)
    aucs = []
    idx = list(lab.index)
    for fold in range(5):
        rng.shuffle(idx)
        hidden = set(idx[: len(idx) // 5])
        prior = prior_all.drop(index=[h for h in hidden if h in prior_all.index]).to_dict()
        prop = la.propagate(G, prior, exclude=infl)
        hy = [(lab[h], prop.get(h, np.nan)) for h in hidden]
        hy = [(a, b) for a, b in hy if not np.isnan(b)]
        if len({a for a, _ in hy}) > 1:
            aucs.append(roc_auc_score([a for a, _ in hy], [b for _, b in hy]))
    return {"labelled_users": int(len(lab)), "ai_share": float(lab.mean()),
            "assortativity": float(assort), "labelled_subgraph_edges": H.number_of_edges(),
            "neighbour_vote": {"n": len(ys), "auc": float(auc_nb)},
            "label_propagation_hidden20": {"folds": len(aucs), "auc_mean": float(np.mean(aucs)) if aucs else None,
                                           "auc_std": float(np.std(aucs)) if aucs else None}}


# --------------------------------------------------------------------------- 4. node2vec + accounts

def node2vec_walks(G, starts, num_walks=5, walk_len=15, p=1.0, q=0.5, hub_deg=300, seed=42):
    """node2vec biased walks (Grover & Leskovec 2016). For hubs with more than `hub_deg`
    neighbours the second-order bias is skipped (first-order weighted step) to stay fast."""
    U = G.to_undirected()
    rng = np.random.default_rng(seed)
    nbrs = {n: list(U.neighbors(n)) for n in U}
    wts = {n: np.array([U[n][m].get("weight", 1.0) for m in nbrs[n]]) for n in U}
    nbr_set = {n: set(v) for n, v in nbrs.items() if len(v) <= hub_deg}
    walks = []
    for _ in range(num_walks):
        for s in rng.permutation(starts):
            walk = [s]
            while len(walk) < walk_len:
                cur = walk[-1]
                cand = nbrs[cur]
                if not cand:
                    break
                w = wts[cur]
                if len(walk) > 1 and len(cand) <= hub_deg:
                    prev = walk[-2]
                    ps = nbr_set.get(prev)
                    bias = np.array([1 / p if c == prev else 1.0 if (ps is not None and c in ps)
                                     else 1 / q for c in cand])
                    w = w * bias
                walk.append(cand[rng.choice(len(cand), p=w / w.sum())])
            walks.append(walk)
    return walks


def exp_accounts(con, G, users, dim=32, seed=42):
    from gensim.models import Word2Vec
    infl = set(users.index[users.is_influencer == 1])
    lab = users[(users.ai_label.notna()) & (users.is_influencer == 0)].copy()

    tf = pd.read_sql_query("""
        SELECT lower(t.author) AS user, AVG(f.n_chars) n_chars, AVG(f.num_emojis) emojis,
               AVG(f.num_caps_words) caps, AVG(f.contains_link) links, AVG(f.num_tagged_people) tags,
               AVG(f.tagged_grok) grok, AVG(f.used_slang) slang, AVG(t.likes) likes
        FROM tweets t JOIN text_features f ON f.tweet_id = t.tweet_id
        WHERE t.level > 0 GROUP BY 1""", con).set_index("user")
    behaviour = tf.reindex(lab.index).fillna(0)

    membership = lab.community
    comm_ai = {}
    for c, g in lab.groupby("community"):
        s, n = g.ai_label.sum(), len(g)
        for u, y in g.ai_label.items():  # leave-one-out to avoid label leakage
            comm_ai[u] = (s - y) / (n - 1) if n > 1 else np.nan
    graph = pd.DataFrame({
        "log_pagerank": np.log(lab.pagerank), "log_hub": np.log(lab.hub + 1e-12),
        "log_auth": np.log(lab.authority + 1e-12), "in_deg": np.log1p(lab.in_degree),
        "out_deg": np.log1p(lab.out_degree), "w_out": np.log1p(lab.w_out_degree),
        "community_ai_loo": pd.Series(comm_ai).reindex(lab.index),
        "community_size": np.log1p(membership.map(membership.value_counts())),
    }, index=lab.index).fillna(lab.ai_label.mean())

    t = time.time()
    U = G.to_undirected()
    core = set(nx.k_core(U, 2).nodes())
    starts = np.array(sorted(core | set(lab.index)))
    walks = node2vec_walks(G, starts)
    w2v = Word2Vec(walks, vector_size=dim, window=5, min_count=1, sg=1, workers=4, epochs=3, seed=seed)
    emb = pd.DataFrame([w2v.wv[u] if u in w2v.wv else np.zeros(dim) for u in lab.index],
                       index=lab.index, columns=[f"n2v_{i}" for i in range(dim)])
    n2v_time = time.time() - t

    y = lab.ai_label.astype(int).values
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    sets = {"behaviour (text style)": behaviour, "graph centrality + community": graph,
            "node2vec": emb, "graph + node2vec": pd.concat([graph, emb], axis=1),
            "all": pd.concat([behaviour, graph, emb], axis=1)}
    results = {}
    for name, X in sets.items():
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        s = cross_validate(clf, X.values, y, cv=cv, scoring=["roc_auc", "f1"])
        results[name] = {"auc": float(s["test_roc_auc"].mean()), "auc_std": float(s["test_roc_auc"].std()),
                         "f1": float(s["test_f1"].mean()), "n_features": X.shape[1]}
    return {"n_users": int(len(lab)), "ai_share": float(y.mean()),
            "node2vec": {"walks": len(walks), "dim": dim, "p": 1.0, "q": 0.5, "seconds": round(n2v_time, 1)},
            "cv5_logreg": results}


# --------------------------------------------------------------------------- 5. opinion

def exp_opinion(con, as_of):
    df = opinion.scored_comments(con, as_of)
    df["is_ai"] = df.ai_confidence >= config.AI_THRESHOLD
    ct = pd.crosstab(df.is_ai, df.sentiment_label)
    chi2, p, _, _ = stats.chi2_contingency(ct)
    dist = (ct.T / ct.sum(axis=1)).T
    by_level = df.groupby(["level", "is_ai"]).sentiment_label.value_counts(normalize=True).unstack().round(3)
    inf = opinion.influencer_opinion(df)
    big = inf[inf.n_ai >= 50]

    plt.figure(figsize=(5, 4))
    colors = {"hype": "#27ae60", "defaming": "#c0392b", "polarising": "#8e44ad", "none": "#7f8c8d"}
    for t, g in big.groupby("spam_type"):
        plt.scatter(g.hype_lift, g.defame_lift, s=np.sqrt(g.n_comments) * 2, alpha=.7,
                    color=colors.get(t, "#bbb"), label=f"{t} ({len(g)})")
    plt.axvline(opinion.LIFT, ls="--", c="#555", lw=.8); plt.axhline(opinion.LIFT, ls="--", c="#555", lw=.8)
    plt.xlabel("hype lift  P(pos|AI) / P(pos|human)"); plt.ylabel("defame lift  P(neg|AI) / P(neg|human)")
    plt.legend(fontsize=8); plt.title("Opinion spam type per thread owner (>=50 AI comments)")
    _fig("opinion_spam_matrix.png")

    show = ["influencer", "n_comments", "ai_ratio", "pos_ai", "pos_human", "neg_ai", "neg_human",
            "hype_lift", "hype_lo", "hype_hi", "defame_lift", "defame_lo", "defame_hi"]
    hyped = big[big.spam_type.isin(["hype", "polarising"])]
    defamed = big[big.spam_type.isin(["defaming", "polarising"])]
    unstable = big[(big.hype_lift >= opinion.LIFT) & ~(big.hype_lo > 1)]
    return {"sentiment_by_ai": {str(k): v for k, v in dist.round(3).to_dict("index").items()},
            "chi2": float(chi2), "p": float(p), "n": int(len(df)),
            "sentiment_by_level": {f"level{l}_{'ai' if a else 'human'}": r.to_dict()
                                   for (l, a), r in by_level.iterrows()},
            "spam_type_counts_all": inf.spam_type.value_counts().to_dict(),
            "spam_type_counts_50plus_ai": big.spam_type.value_counts().to_dict(),
            "lift_above_threshold_but_ci_includes_1": int(len(unstable)),
            # ranked by the lower bound of the 95% interval, i.e. the most certain cases first
            "top_hype": hyped.nlargest(5, "hype_lo")[show].round(3).to_dict("records"),
            "top_defaming": defamed.nlargest(5, "defame_lo")[show].round(3).to_dict("records")}


# --------------------------------------------------------------------------- 6. temporal

def exp_temporal(con):
    dm = pd.read_sql_query("SELECT * FROM daily_metrics ORDER BY as_of", con)
    if dm.empty:
        return {}
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(pd.to_datetime(dm.as_of), dm.n_new_tweets, color="#bdc3c7", label="new tweets")
    ax.set_ylabel("new tweets / day")
    ax2 = ax.twinx()
    ax2.plot(pd.to_datetime(dm.as_of), dm.ai_ratio_new, color="#c0392b", marker="o", ms=3,
             label="AI-like share of new comments")
    ax2.set_ylabel("AI-like share"); ax2.set_ylim(0, 0.6)
    fig.autofmt_xdate(); ax.set_title("Daily snapshots (replay of the seed crawl)")
    _fig("daily_trend.png")
    return {"days": len(dm), "first": dm.as_of.iloc[0], "last": dm.as_of.iloc[-1],
            "ai_ratio_new_mean": float(dm.ai_ratio_new.mean()),
            "ai_ratio_new_min_max": [float(dm.ai_ratio_new.min()), float(dm.ai_ratio_new.max())],
            "modularity_range": [float(dm.modularity.min()), float(dm.modularity.max())],
            "users_first_last": [int(dm.n_users.iloc[0]), int(dm.n_users.iloc[-1])]}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--as-of", default=None)
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    con = storage.connect()
    as_of = args.as_of or con.execute("SELECT MAX(substr(created_at,1,10)) FROM tweets").fetchone()[0]
    G = la.build_graph(con, as_of)
    comments = opinion.scored_comments(con, as_of)
    users = snapshot.user_table(con, comments, as_of)
    infl = {i for (i,) in con.execute("SELECT DISTINCT lower(influencer) FROM tweets")}
    users["is_influencer"] = users.index.isin(infl).astype(int)
    pr, _, _ = la.pagerank(G)
    hub, auth, _ = la.hits(G)
    membership, _, _ = la.communities(G)
    users["pagerank"], users["hub"] = users.index.map(pr), users.index.map(hub)
    users["authority"], users["community"] = users.index.map(auth), users.index.map(membership)
    users["in_degree"] = users.index.map(G.in_degree)
    users["out_degree"] = users.index.map(G.out_degree)
    users["w_out_degree"] = users.index.map(lambda u: G.out_degree(u, weight="weight"))

    results = {"as_of": as_of, "graph": {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
               "reply_edges": sum(1 for *_, d in G.edges(data=True) if d["reply"]),
               "mention_edges": sum(1 for *_, d in G.edges(data=True) if d["mention"]),
               "weakly_connected_components": nx.number_weakly_connected_components(G),
               "thread_owners": len(infl)}}
    for name, fn in [("ranking", lambda: exp_ranking(G, users)),
                     ("communities", lambda: exp_communities(G, users)),
                     ("homophily", lambda: exp_homophily(G, users)),
                     ("accounts", lambda: exp_accounts(con, G, users)),
                     ("opinion", lambda: exp_opinion(con, as_of)),
                     ("temporal", lambda: exp_temporal(con))]:
        t = time.time()
        results[name] = fn()
        print(f"{name}: done in {time.time() - t:.0f}s", flush=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
