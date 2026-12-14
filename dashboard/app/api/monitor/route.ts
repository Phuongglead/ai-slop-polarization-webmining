import { NextRequest, NextResponse } from "next/server";
import { DatabaseSync } from "node:sqlite";
import { createHash } from "crypto";
import { existsSync } from "fs";
import path from "path";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

// Same database the web-mining pipeline (webmining/run_daily.py) writes to.
const DATA_DIR =
  process.env.WEBMINING_DATA_DIR ??
  path.join(process.cwd(), "..", "data-ai-slop-detector");
const DB_PATH = path.join(DATA_DIR, "webmining.db");
const ACCOUNTS_DB = path.join(DATA_DIR, "twscrape_accounts.db");

type Row = Record<string, unknown>;

function open(file: string) {
  return new DatabaseSync(file, { readOnly: true });
}

// Ordinary accounts are pseudonymised exactly like webmining/privacy.py;
// only thread owners (public figures whose posts were crawled) keep their handle.
function pseudonym(user: string) {
  return "user_" + createHash("sha1").update(user.toLowerCase()).digest("hex").slice(0, 6);
}

function crawlerAccounts(): number {
  if (!existsSync(ACCOUNTS_DB)) return 0;
  try {
    const db = open(ACCOUNTS_DB);
    const row = db.prepare("SELECT COUNT(*) AS n FROM accounts WHERE active = 1").get() as Row;
    db.close();
    return Number(row?.n ?? 0);
  } catch {
    return 0;
  }
}

function overview(db: DatabaseSync) {
  const days = db
    .prepare(
      `SELECT as_of, n_tweets, n_new_tweets, n_users, n_edges, n_scored, ai_ratio, ai_ratio_new,
              pos_ratio, neg_ratio, neu_ratio, n_communities, modularity, ai_assortativity
       FROM daily_metrics ORDER BY as_of`
    )
    .all();
  const runs = db
    .prepare(
      `SELECT run_id, started_at, finished_at, mode, as_of, status, n_new_tweets
       FROM runs ORDER BY run_id DESC LIMIT 5`
    )
    .all();
  return { days, runs, crawlerAccounts: crawlerAccounts() };
}

function dayDetail(db: DatabaseSync, day: string) {
  const owners = new Set(
    (db.prepare("SELECT DISTINCT lower(influencer) AS u FROM tweets").all() as Row[]).map((r) =>
      String(r.u)
    )
  );
  const show = (u: unknown) => {
    const s = String(u ?? "");
    return owners.has(s.toLowerCase()) ? s.toLowerCase() : pseudonym(s);
  };

  const top = (
    db
      .prepare(
        `SELECT user, is_influencer, pagerank, ai_mean, n_scored, community
         FROM user_metrics WHERE as_of = ? ORDER BY pagerank DESC LIMIT 8`
      )
      .all(day) as Row[]
  ).map((r) => ({ ...r, user: show(r.user) }));

  const communities = db
    .prepare(
      `SELECT community, size, n_scored_users, ai_user_ratio
       FROM community_metrics WHERE as_of = ? ORDER BY size DESC LIMIT 6`
    )
    .all(day);

  const spamCounts = db
    .prepare(
      `SELECT spam_type, COUNT(*) AS n FROM influencer_opinion
       WHERE as_of = ? AND n_ai >= 50 GROUP BY spam_type`
    )
    .all(day);
  const spamTop = db
    .prepare(
      `SELECT influencer, n_comments, ai_ratio, hype_lift, defame_lift, spam_type
       FROM influencer_opinion
       WHERE as_of = ? AND n_ai >= 50 AND spam_type IN ('hype', 'defaming', 'polarising')
       ORDER BY max(hype_lift, defame_lift) DESC LIMIT 6`
    )
    .all(day);

  const feed = (
    db
      .prepare(
        `SELECT t.created_at, t.author, t.influencer, t.level, t.content,
                s.ai_confidence, s.sentiment_label
         FROM tweets t JOIN scores s ON s.tweet_id = t.tweet_id
         WHERE t.level > 0 AND t.created_at >= ? AND t.created_at <= ?
         ORDER BY t.created_at DESC LIMIT 12`
      )
      .all(`${day}T00:00:00Z`, `${day}T23:59:59Z`) as Row[]
  ).map((r) => ({
    ...r,
    author: show(r.author),
    influencer: String(r.influencer ?? "").toLowerCase(),
    content: String(r.content ?? "")
      .replace(/^(\s*@\w{1,15})+\s*/, "") // auto-inserted reply prefix
      .replace(/@(\w{1,15})/g, (_, u: string) => "@" + show(u))
      .replace(/\s+/g, " ")
      .slice(0, 220),
  }));

  return { day, top, communities, spamCounts, spamTop, feed };
}

export async function GET(req: NextRequest) {
  if (!existsSync(DB_PATH)) {
    return NextResponse.json(
      { error: `pipeline database not found: ${DB_PATH}` },
      { status: 404 }
    );
  }
  const db = open(DB_PATH);
  try {
    const day = req.nextUrl.searchParams.get("day");
    return NextResponse.json(day ? dayDetail(db, day) : overview(db));
  } catch (e) {
    console.error("monitor API:", e);
    return NextResponse.json({ error: "failed to read pipeline database" }, { status: 500 });
  } finally {
    db.close();
  }
}
