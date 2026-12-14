"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Network,
  Pause,
  Play,
  Radio,
  RotateCcw,
  Share2,
  Users,
} from "lucide-react";

type Day = {
  as_of: string;
  n_tweets: number;
  n_new_tweets: number;
  n_users: number;
  n_edges: number;
  n_scored: number;
  ai_ratio: number;
  ai_ratio_new: number;
  pos_ratio: number;
  neg_ratio: number;
  neu_ratio: number;
  n_communities: number;
  modularity: number;
  ai_assortativity: number;
};

type Run = {
  run_id: number;
  started_at: string;
  mode: string;
  status: string;
  n_new_tweets: number;
};

type Overview = { days: Day[]; runs: Run[]; crawlerAccounts: number };

type Detail = {
  day: string;
  top: { user: string; is_influencer: number; pagerank: number; ai_mean: number | null; n_scored: number }[];
  communities: { community: number; size: number; n_scored_users: number; ai_user_ratio: number | null }[];
  spamCounts: { spam_type: string; n: number }[];
  spamTop: { influencer: string; n_comments: number; ai_ratio: number; hype_lift: number; defame_lift: number; spam_type: string }[];
  feed: { created_at: string; author: string; influencer: string; level: number; content: string; ai_confidence: number; sentiment_label: string }[];
};

const SPEEDS = [5, 10, 20];
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

// Day and month only: the replay is about how the indicators evolve, not the calendar year.
const shortDate = (iso: string) => `${iso.slice(8, 10)} ${MONTHS[Number(iso.slice(5, 7)) - 1]}`;
const pct = (v: number | null | undefined, d = 1) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`);

function Kpi({ label, value, sub, icon: Icon }: { label: string; value: string; sub: string; icon: React.ElementType }) {
  return (
    <div className="bg-slate-800 p-5 rounded-xl border border-slate-700">
      <div className="flex justify-between items-start">
        <p className="text-slate-400 text-sm font-medium">{label}</p>
        <Icon className="w-5 h-5 text-blue-400" />
      </div>
      <p className="text-2xl font-bold text-white mt-2 tabular-nums">{value}</p>
      <p className="text-xs text-slate-500 mt-2">{sub}</p>
    </div>
  );
}

function TrendChart({ days, upto }: { days: Day[]; upto: number }) {
  const W = 720, H = 200, P = 32;
  const maxNew = Math.max(...days.map((d) => d.n_new_tweets), 1);
  const x = (i: number) => P + (i * (W - 2 * P)) / Math.max(days.length - 1, 1);
  const bw = Math.max(((W - 2 * P) / days.length) * 0.7, 2);
  const yBar = (v: number) => H - P - (v / maxNew) * (H - 2 * P);
  const yAi = (v: number) => H - P - (v / 0.5) * (H - 2 * P); // AI share axis 0–50%
  const shown = days.slice(0, upto + 1);
  const line = shown.map((d, i) => `${i ? "L" : "M"}${x(i)},${yAi(d.ai_ratio_new)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-52">
      {[0, 0.25, 0.5].map((t) => (
        <g key={t}>
          <line x1={P} x2={W - P} y1={yAi(t)} y2={yAi(t)} stroke="#1e293b" />
          <text x={W - P + 4} y={yAi(t) + 4} fontSize="10" fill="#64748b">{`${t * 100}%`}</text>
        </g>
      ))}
      {shown.map((d, i) => (
        <rect
          key={d.as_of}
          x={x(i) - bw / 2}
          y={yBar(d.n_new_tweets)}
          width={bw}
          height={H - P - yBar(d.n_new_tweets)}
          rx="2"
          fill={i === upto ? "#64748b" : "#334155"}
        />
      ))}
      <path d={line} fill="none" stroke="#f87171" strokeWidth="2" />
      {shown.length > 0 && (
        <circle cx={x(upto)} cy={yAi(shown[upto].ai_ratio_new)} r="4" fill="#f87171" />
      )}
      <text x={P} y={H - 8} fontSize="10" fill="#64748b">{shortDate(days[0].as_of)}</text>
      <text x={W - P} y={H - 8} fontSize="10" fill="#64748b" textAnchor="end">
        {shortDate(days[days.length - 1].as_of)}
      </text>
    </svg>
  );
}

export default function LiveMonitor() {
  const [overview, setOverview] = useState<Overview | null>(null);
  const [detail, setDetail] = useState<Detail | null>(null);
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(10);
  const [error, setError] = useState<string | null>(null);

  // The pipeline writes new runs into the same database, so the overview is re-read every minute.
  const loadOverview = useCallback(() => {
    fetch("/api/monitor")
      .then((r) => r.json())
      .then((d) => (d.error ? setError(d.error) : setOverview(d)))
      .catch(() => setError("cannot reach the monitor API"));
  }, []);
  useEffect(() => {
    loadOverview();
    const t = setInterval(loadOverview, 60_000);
    return () => clearInterval(t);
  }, [loadOverview]);

  const days = useMemo(() => overview?.days ?? [], [overview]);
  const cur = days[idx];

  useEffect(() => {
    if (!cur) return;
    fetch(`/api/monitor?day=${cur.as_of}`)
      .then((r) => r.json())
      .then((d) => !d.error && setDetail(d));
  }, [cur]);

  useEffect(() => {
    if (!playing || !days.length) return;
    const t = setInterval(() => {
      setIdx((i) => {
        if (i >= days.length - 1) {
          setPlaying(false);
          return i;
        }
        return i + 1;
      });
    }, speed * 1000);
    return () => clearInterval(t);
  }, [playing, speed, days.length]);

  if (error) {
    return (
      <div className="bg-slate-800 border border-red-500/40 rounded-xl p-6 text-slate-300">
        <AlertTriangle className="inline w-5 h-5 text-red-400 mr-2" />
        {error}
      </div>
    );
  }
  if (!overview || !cur) return <p className="text-slate-400">Loading pipeline database…</p>;

  const prev = days[idx - 1];
  const lastRun = overview.runs[0];
  const spam = Object.fromEntries((detail?.spamCounts ?? []).map((s) => [s.spam_type, s.n]));
  const liveReady = overview.crawlerAccounts > 0;

  return (
    <div className="space-y-6">
      {/* Mode banner */}
      <div className="bg-amber-500/10 border border-amber-500/30 rounded-xl p-4 flex flex-wrap items-center gap-4 justify-between">
        <div className="flex items-start gap-3">
          <Radio className="w-5 h-5 text-amber-400 mt-0.5" />
          <div>
            <p className="text-amber-300 font-semibold text-sm">REPLAY MODE</p>
            <p className="text-slate-300 text-sm">
              The collected crawl is replayed day by day through the same pipeline outputs
              (1 day = {speed} s). Live mode runs <span className="font-mono">run_daily.py</span>{" "}
              every hour and appears here automatically.
            </p>
          </div>
        </div>
        <div className="text-xs font-mono text-slate-400 space-y-1">
          <p>
            Live crawler:{" "}
            {liveReady ? (
              <span className="text-emerald-400">{overview.crawlerAccounts} X account(s) ready</span>
            ) : (
              <span className="text-amber-400">waiting for X account cookies</span>
            )}
          </p>
          {lastRun && (
            <p>
              Last pipeline run #{lastRun.run_id}: {lastRun.mode} · {lastRun.status}
            </p>
          )}
        </div>
      </div>

      {/* Controls */}
      <div className="bg-slate-800 border border-slate-700 rounded-xl p-4 flex flex-wrap items-center gap-4">
        <button
          onClick={() => {
            if (idx >= days.length - 1) setIdx(0);
            setPlaying((p) => !p);
          }}
          className="flex items-center gap-2 bg-blue-600 hover:bg-blue-500 text-white px-4 py-2 rounded-lg text-sm font-medium"
        >
          {playing ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
          {playing ? "Pause" : "Play"}
        </button>
        <button
          onClick={() => {
            setPlaying(false);
            setIdx(0);
          }}
          className="flex items-center gap-2 text-slate-300 hover:text-white px-3 py-2 rounded-lg text-sm border border-slate-600"
        >
          <RotateCcw className="w-4 h-4" /> Restart
        </button>
        <label className="text-sm text-slate-400 flex items-center gap-2">
          Speed
          <select
            value={speed}
            onChange={(e) => setSpeed(Number(e.target.value))}
            className="bg-slate-900 border border-slate-600 rounded px-2 py-1 text-slate-200"
          >
            {SPEEDS.map((s) => (
              <option key={s} value={s}>{`1 day / ${s} s`}</option>
            ))}
          </select>
        </label>
        <div className="flex-1 min-w-[200px]">
          <input
            type="range"
            min={0}
            max={days.length - 1}
            value={idx}
            onChange={(e) => {
              setPlaying(false);
              setIdx(Number(e.target.value));
            }}
            className="w-full accent-blue-500"
          />
        </div>
        <p className="text-sm font-mono text-white tabular-nums">
          Day {idx + 1}/{days.length} · {shortDate(cur.as_of)}
        </p>
      </div>

      {/* KPIs */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <Kpi
          label="Tweets collected"
          value={cur.n_tweets.toLocaleString()}
          sub={`+${cur.n_new_tweets.toLocaleString()} new this day`}
          icon={Activity}
        />
        <Kpi
          label="Interaction graph"
          value={`${cur.n_users.toLocaleString()} nodes`}
          sub={`${cur.n_edges.toLocaleString()} reply / mention edges`}
          icon={Share2}
        />
        <Kpi
          label="AI-like comments"
          value={pct(cur.ai_ratio)}
          sub={`${pct(cur.ai_ratio_new)} of this day's new comments`}
          icon={AlertTriangle}
        />
        <Kpi
          label="Communities (Louvain)"
          value={`${cur.n_communities}`}
          sub={`Q = ${cur.modularity.toFixed(3)} · AI assortativity ${cur.ai_assortativity >= 0 ? "+" : ""}${cur.ai_assortativity.toFixed(3)}`}
          icon={Network}
        />
      </div>

      {/* Trend + opinion spam */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-slate-800 border border-slate-700 rounded-xl p-5">
          <div className="flex justify-between items-center mb-2">
            <h3 className="text-white font-semibold">New comments per day and AI-like share</h3>
            <p className="text-xs text-slate-400">
              <span className="inline-block w-3 h-3 bg-slate-600 rounded-sm mr-1 align-middle" />new tweets
              <span className="inline-block w-3 h-0.5 bg-red-400 ml-3 mr-1 align-middle" />AI-like share (new)
            </p>
          </div>
          <TrendChart days={days} upto={idx} />
          {prev && (
            <p className="text-xs text-slate-500">
              Graph grew by {(cur.n_users - prev.n_users).toLocaleString()} nodes since the previous snapshot.
            </p>
          )}
        </div>
        <div className="bg-slate-800 border border-slate-700 rounded-xl p-5">
          <h3 className="text-white font-semibold mb-1">Opinion spam per thread owner</h3>
          <p className="text-xs text-slate-500 mb-4">owners with ≥ 50 AI-like comments</p>
          <div className="grid grid-cols-2 gap-3 mb-4">
            {[
              ["hype", "text-blue-400"],
              ["defaming", "text-orange-400"],
              ["polarising", "text-emerald-400"],
              ["none", "text-slate-400"],
            ].map(([k, c]) => (
              <div key={k} className="bg-slate-900 rounded-lg p-3">
                <p className={`text-xl font-bold tabular-nums ${c}`}>{spam[k] ?? 0}</p>
                <p className="text-xs text-slate-400">{k === "none" ? "neither" : k}</p>
              </div>
            ))}
          </div>
          <div className="space-y-2">
            {(detail?.spamTop ?? []).map((s) => (
              <div key={s.influencer} className="flex justify-between text-sm">
                <span className="text-slate-300 truncate">{s.influencer}</span>
                <span className={s.spam_type === "defaming" ? "text-orange-400" : s.spam_type === "hype" ? "text-blue-400" : "text-emerald-400"}>
                  {s.spam_type} ×{Math.max(s.hype_lift, s.defame_lift).toFixed(2)}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* PageRank + communities + feed */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-slate-800 border border-slate-700 rounded-xl p-5">
          <h3 className="text-white font-semibold mb-3">Top accounts by PageRank</h3>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-slate-500 text-xs text-left">
                <th className="pb-2">Account</th>
                <th className="pb-2 text-right">PageRank</th>
                <th className="pb-2 text-right">AI</th>
              </tr>
            </thead>
            <tbody>
              {(detail?.top ?? []).map((u) => (
                <tr key={u.user} className="border-t border-slate-700/60">
                  <td className="py-1.5 text-slate-200 truncate max-w-[140px]">{u.user}</td>
                  <td className="py-1.5 text-right font-mono text-slate-300">{u.pagerank.toFixed(4)}</td>
                  <td className="py-1.5 text-right font-mono text-slate-400">
                    {u.ai_mean == null || u.n_scored === 0 ? "–" : u.ai_mean.toFixed(2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="bg-slate-800 border border-slate-700 rounded-xl p-5">
          <h3 className="text-white font-semibold mb-3">Largest communities</h3>
          <div className="space-y-3">
            {(detail?.communities ?? []).map((c) => (
              <div key={c.community}>
                <div className="flex justify-between text-xs text-slate-400 mb-1">
                  <span>
                    #{c.community} · {c.size.toLocaleString()} accounts
                  </span>
                  <span>AI-like {pct(c.ai_user_ratio, 0)}</span>
                </div>
                <div className="h-2 bg-slate-900 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-red-400/80 rounded-full"
                    style={{ width: `${Math.min((c.ai_user_ratio ?? 0) * 100, 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-slate-800 border border-slate-700 rounded-xl p-5">
          <h3 className="text-white font-semibold mb-3 flex items-center gap-2">
            <Users className="w-4 h-4 text-blue-400" /> Incoming comments
          </h3>
          <div className="space-y-3 max-h-[360px] overflow-y-auto pr-1">
            {(detail?.feed ?? []).map((f, i) => (
              <div key={`${f.created_at}-${i}`} className="bg-slate-900 rounded-lg p-3">
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-400 truncate">
                    {f.author} → {f.influencer} · {f.created_at.slice(11, 16)}
                  </span>
                  <span
                    className={`font-mono ${f.ai_confidence >= 0.5 ? "text-red-400" : "text-emerald-400"}`}
                  >
                    AI {f.ai_confidence.toFixed(2)}
                  </span>
                </div>
                <p className="text-sm text-slate-300 leading-snug">{f.content}</p>
                <p className="text-[11px] text-slate-500 mt-1">{f.sentiment_label}</p>
              </div>
            ))}
            {detail && detail.feed.length === 0 && (
              <p className="text-sm text-slate-500">No new comments on this day.</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
