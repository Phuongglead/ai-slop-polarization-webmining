"""Daily snapshot: rebuild the graph up to a date, run link analysis + opinion mining, store results."""
import json
import time

import networkx as nx
import numpy as np
import pandas as pd

from . import config, linkanalysis as la, opinion, storage

TOP_N = 2000


def user_table(con, comments: pd.DataFrame, as_of: str) -> pd.DataFrame:
    n_tweets = pd.read_sql_query(
        "SELECT lower(author) AS user, COUNT(*) AS n_tweets FROM tweets WHERE created_at <= ? GROUP BY 1",
        con, params=(f"{as_of}T23:59:59Z",)).set_index("user")
    g = comments.groupby("author")
    users = n_tweets.join(pd.DataFrame({"n_scored": g.size(), "ai_mean": g.ai_confidence.mean()}))
    users = users.join(opinion.user_sentiment(comments))
    users["n_scored"] = users["n_scored"].fillna(0).astype(int)
    enough = users.n_scored >= config.MIN_USER_COMMENTS
    users["ai_label"] = np.where(enough, (users.ai_mean >= config.AI_THRESHOLD).astype(float), np.nan)
    return users


def snapshot(con, as_of: str, betweenness_k: int = 0, log=print) -> dict:
    t0 = time.time()
    G = la.build_graph(con, as_of)
    pr, pr_iters, _ = la.pagerank(G)
    hub, auth, _ = la.hits(G)
    nx_pr = nx.pagerank(G, alpha=config.PAGERANK_DAMPING, weight="weight", tol=1e-12, max_iter=500)
    pr_diff = max(abs(pr[n] - nx_pr[n]) for n in G) if len(G) else 0.0
    membership, comms, Q = la.communities(G)
    btw = la.betweenness(G, k=betweenness_k) if betweenness_k else {}

    comments = opinion.scored_comments(con, as_of)
    users = user_table(con, comments, as_of)
    influencers = {i for (i,) in con.execute("SELECT DISTINCT lower(influencer) FROM tweets")}

    prior = users.loc[(users.n_scored > 0) & ~users.index.isin(influencers), "ai_mean"].to_dict()
    prop = la.propagate(G, prior, exclude=influencers)

    users["is_influencer"] = users.index.isin(influencers).astype(int)
    users["pagerank"] = users.index.map(pr)
    users["hub"] = users.index.map(hub)
    users["authority"] = users.index.map(auth)
    users["in_degree"] = users.index.map(lambda u: G.in_degree(u) if u in G else 0)
    users["out_degree"] = users.index.map(lambda u: G.out_degree(u) if u in G else 0)
    users["w_in_degree"] = users.index.map(lambda u: G.in_degree(u, weight="weight") if u in G else 0)
    users["w_out_degree"] = users.index.map(lambda u: G.out_degree(u, weight="weight") if u in G else 0)
    users["betweenness"] = users.index.map(btw) if btw else np.nan
    users["community"] = users.index.map(membership)
    users["propagated_ai"] = users.index.map(prop)
    users["suspicion"] = users.propagated_ai * np.minimum(1.0, users.n_scored / config.MIN_USER_COMMENTS)
    users.loc[users.is_influencer == 1, "suspicion"] = np.nan

    # homophily: do AI-labelled accounts interact with each other more than chance?
    labelled = users.ai_label.dropna()
    H = G.to_undirected().subgraph(labelled.index).copy()
    nx.set_node_attributes(H, labelled.astype(int).to_dict(), "ai")
    assort = nx.attribute_assortativity_coefficient(H, "ai") if H.number_of_edges() else np.nan

    day = comments[comments.created_at.str[:10] == as_of]
    n_new = con.execute("SELECT COUNT(*) FROM tweets WHERE substr(created_at,1,10) = ?", (as_of,)).fetchone()[0]
    sent = comments.sentiment_label.value_counts(normalize=True)
    metrics = {
        "as_of": as_of,
        "n_tweets": int(users.n_tweets.sum()), "n_new_tweets": n_new,
        "n_users": G.number_of_nodes(), "n_edges": G.number_of_edges(),
        "n_scored": len(comments),
        "ai_ratio": float((comments.ai_confidence >= config.AI_THRESHOLD).mean()) if len(comments) else None,
        "ai_ratio_new": float((day.ai_confidence >= config.AI_THRESHOLD).mean()) if len(day) else None,
        "pos_ratio": float(sent.get("positive", 0)), "neg_ratio": float(sent.get("negative", 0)),
        "neu_ratio": float(sent.get("neutral", 0)),
        "n_communities": len(comms), "modularity": float(Q),
        "ai_assortativity": None if np.isnan(assort) else float(assort),
        "pagerank_iters": pr_iters, "pagerank_max_diff_vs_nx": float(pr_diff),
    }

    # communities
    comm_rows = []
    for cid, members in enumerate(comms):
        if len(members) < 10:
            continue
        sub = users.loc[users.index.intersection(list(members))]
        lab = sub.ai_label.dropna()
        top = sub.sort_values("pagerank", ascending=False).head(5).index.tolist()
        comm_rows.append({
            "as_of": as_of, "community": cid, "size": len(members), "n_scored_users": len(lab),
            "ai_user_ratio": float(lab.mean()) if len(lab) else None,
            "ai_mean": float(sub.ai_mean.mean()) if sub.ai_mean.notna().any() else None,
            "top_users": json.dumps(top), "influencers": json.dumps(sorted(set(members) & influencers)),
        })

    # users worth keeping per day: influencers, top PageRank, top suspicion, all labelled
    keep = (users.is_influencer == 1) | users.ai_label.notna() \
        | users.index.isin(users.pagerank.nlargest(TOP_N).index) \
        | users.index.isin(users.suspicion.nlargest(TOP_N).index)
    urows = users[keep].reset_index().rename(columns={"index": "user"})
    urows["as_of"] = as_of
    ucols = ["as_of", "user", "is_influencer", "n_tweets", "n_scored", "ai_mean", "ai_label",
             "propagated_ai", "pagerank", "hub", "authority", "in_degree", "out_degree",
             "w_in_degree", "w_out_degree", "betweenness", "community", "pos_ratio", "neg_ratio",
             "suspicion"]
    urows = urows[ucols].astype(object).where(urows[ucols].notna(), None)

    op = opinion.influencer_opinion(comments)
    op.insert(0, "as_of", as_of)
    op = op.astype(object).where(op.notna(), None)

    for table in ("daily_metrics", "user_metrics", "community_metrics", "influencer_opinion"):
        con.execute(f"DELETE FROM {table} WHERE as_of = ?", (as_of,))
    storage.replace_rows(con, "daily_metrics", [metrics], list(metrics))
    storage.replace_rows(con, "user_metrics", urows.to_dict("records"), ucols)
    if comm_rows:
        storage.replace_rows(con, "community_metrics", comm_rows, list(comm_rows[0]))
    storage.replace_rows(con, "influencer_opinion", op.to_dict("records"), list(op.columns))
    con.commit()
    log(f"snapshot {as_of}: {metrics['n_users']} users, {metrics['n_edges']} edges, "
        f"{len(comms)} communities (Q={Q:.3f}), AI ratio {metrics['ai_ratio']:.3f}, "
        f"assortativity {metrics['ai_assortativity']}, {time.time() - t0:.0f}s")
    return metrics
