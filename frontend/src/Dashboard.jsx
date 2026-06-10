/**
 * Dashboard.jsx
 *
 * RESPONSIBILITY: Crime analytics dashboard + ML case outcome predictor.
 *
 * TWO TABS:
 *   Analytics  → crime statistics charts (data from GET /analytics)
 *   Predict    → Random Forest prediction form (POST /predict)
 *
 * ANALYTICS SECTION:
 *   - 4 stat cards: total cases, conviction rate, states, years
 *   - BarChart:  crimes by state (top 10)
 *   - LineChart: year-over-year trend
 *   - PieChart:  crime type distribution
 *
 * PREDICTION SECTION:
 *   - Case type selector, evidence score slider, witness count, prior record
 *   - POST /predict → outcome (Win/Lose/Settle) + confidence + feature importance
 *
 * RECHARTS PATTERN:
 *   Every chart is wrapped in <ResponsiveContainer width="100%" height={300}>
 *   This makes charts fill their container and resize with the window.
 *   Without this, Recharts renders at a fixed pixel size.
 */

import axios from 'axios';
import { useEffect, useState } from 'react';
import {
  Bar, BarChart, CartesianGrid, Cell,
  Legend, Line, LineChart, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000';

const CASE_TYPES = [
  { value: 0, label: 'Murder'  },
  { value: 1, label: 'Assault' },
  { value: 2, label: 'Theft'   },
  { value: 3, label: 'Fraud'   },
  { value: 4, label: 'Robbery' },
];

const PIE_COLORS  = ['#6366f1', '#8b5cf6', '#a855f7', '#c084fc', '#e879f9', '#f472b6'];

const OUTCOME_STYLE = {
  Win:    { bg: 'bg-green-50',  border: 'border-green-200', text: 'text-green-700',  bar: 'bg-green-500'  },
  Lose:   { bg: 'bg-red-50',    border: 'border-red-200',   text: 'text-red-700',    bar: 'bg-red-500'    },
  Settle: { bg: 'bg-amber-50',  border: 'border-amber-200', text: 'text-amber-700',  bar: 'bg-amber-500'  },
};

export default function Dashboard() {
  const [tab,         setTab]         = useState('analytics');
  const [analytics,   setAnalytics]   = useState(null);
  const [loading,     setLoading]     = useState(true);
  const [form,        setForm]        = useState({
    case_type: 2, evidence_score: 7, witness_count: 4, prior_record: 0,
  });
  const [prediction,  setPrediction]  = useState(null);
  const [predLoading, setPredLoading] = useState(false);
  const [predError,   setPredError]   = useState('');

  useEffect(() => {
    axios.get(`${API}/analytics`)
      .then(r => setAnalytics(r.data))
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);

  async function handlePredict() {
    setPredLoading(true);
    setPredError('');
    setPrediction(null);
    try {
      const { data } = await axios.post(`${API}/predict`, form);
      setPrediction(data);
    } catch (e) {
      setPredError(e.response?.data?.detail || 'Prediction failed.');
    } finally {
      setPredLoading(false);
    }
  }

  return (
    <div>
      {/* ── Page header ──────────────────────────────────────────────── */}
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-slate-800">Dashboard</h1>
        <p className="text-slate-500 mt-1">
          Crime analytics powered by Pandas + NumPy, and case prediction
          using a Random Forest classifier.
        </p>
      </div>

      {/* ── Tabs ─────────────────────────────────────────────────────── */}
      <div className="flex gap-1 mb-6 bg-slate-100 p-1 rounded-xl w-fit">
        {['analytics', 'predict'].map(t => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`px-5 py-2 rounded-lg text-sm font-medium capitalize transition-colors ${
              tab === t
                ? 'bg-white text-slate-800 shadow-sm'
                : 'text-slate-500 hover:text-slate-700'
            }`}
          >
            {t === 'analytics' ? '📊 Analytics' : '⚡ Predict'}
          </button>
        ))}
      </div>

      {/* ════════════════════════════════════════════════════════════════
          ANALYTICS TAB
      ════════════════════════════════════════════════════════════════ */}
      {tab === 'analytics' && (
        <div>
          {loading ? (
            <div className="grid grid-cols-4 gap-4 mb-6">
              {[...Array(4)].map((_, i) => (
                <div key={i} className="bg-white rounded-2xl border border-slate-200 p-5 animate-pulse">
                  <div className="h-3 bg-slate-100 rounded w-1/2 mb-3" />
                  <div className="h-6 bg-slate-100 rounded w-2/3" />
                </div>
              ))}
            </div>
          ) : analytics ? (
            <>
              {/* Stat cards */}
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
                {[
                  { label: 'Total Cases',       value: analytics.summary.total_cases_registered?.toLocaleString(), color: 'text-indigo-600' },
                  { label: 'Conviction Rate',   value: `${analytics.summary.conviction_rate_pct}%`,               color: 'text-green-600'  },
                  { label: 'States Tracked',    value: analytics.summary.states_tracked,                          color: 'text-blue-600'   },
                  { label: 'Years Covered',     value: analytics.summary.years_covered,                           color: 'text-purple-600' },
                ].map(stat => (
                  <div key={stat.label} className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
                    <p className="text-xs text-slate-500 font-medium uppercase tracking-wide mb-2">
                      {stat.label}
                    </p>
                    <p className={`text-2xl font-bold ${stat.color}`}>{stat.value}</p>
                  </div>
                ))}
              </div>

              {/* BarChart: Crimes by state */}
              <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6 mb-6">
                <h3 className="font-semibold text-slate-700 mb-1">Cases Registered by State</h3>
                <p className="text-xs text-slate-400 mb-5">Top 10 states by total registered cases</p>
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart data={analytics.by_state} margin={{ top: 5, right: 10, left: 10, bottom: 60 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                    <XAxis
                      dataKey="name"
                      tick={{ fontSize: 11, fill: '#94a3b8' }}
                      angle={-40}
                      textAnchor="end"
                      interval={0}
                    />
                    <YAxis tick={{ fontSize: 11, fill: '#94a3b8' }} />
                    <Tooltip
                      formatter={v => [v.toLocaleString(), 'Cases']}
                      contentStyle={{ borderRadius: '8px', border: '1px solid #e2e8f0', fontSize: 12 }}
                    />
                    <Bar dataKey="value" fill="#6366f1" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              {/* LineChart: Year-over-year trend */}
              <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6 mb-6">
                <h3 className="font-semibold text-slate-700 mb-1">Year-over-Year Trend</h3>
                <p className="text-xs text-slate-400 mb-5">Total cases registered across all states per year</p>
                <ResponsiveContainer width="100%" height={240}>
                  <LineChart data={analytics.by_year} margin={{ top: 5, right: 10, left: 10, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                    <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#94a3b8' }} />
                    <YAxis tick={{ fontSize: 11, fill: '#94a3b8' }} />
                    <Tooltip
                      formatter={v => [v.toLocaleString(), 'Cases']}
                      contentStyle={{ borderRadius: '8px', border: '1px solid #e2e8f0', fontSize: 12 }}
                    />
                    <Line
                      type="monotone"
                      dataKey="value"
                      stroke="#6366f1"
                      strokeWidth={2.5}
                      dot={{ fill: '#6366f1', r: 4 }}
                      activeDot={{ r: 6 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* PieChart: Crime type distribution */}
              <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
                <h3 className="font-semibold text-slate-700 mb-1">Crime Type Distribution</h3>
                <p className="text-xs text-slate-400 mb-5">Share of total cases by crime category</p>
                <ResponsiveContainer width="100%" height={280}>
                  <PieChart>
                    <Pie
                      data={analytics.by_type}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      outerRadius={100}
                      label={({ name, percent }) =>
                        `${name} ${(percent * 100).toFixed(0)}%`
                      }
                      labelLine={{ stroke: '#cbd5e1' }}
                    >
                      {analytics.by_type.map((_, i) => (
                        <Cell key={i} fill={PIE_COLORS[i % PIE_COLORS.length]} />
                      ))}
                    </Pie>
                    <Tooltip
                      formatter={v => [v.toLocaleString(), 'Cases']}
                      contentStyle={{ borderRadius: '8px', border: '1px solid #e2e8f0', fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </>
          ) : (
            <div className="bg-red-50 border border-red-200 rounded-2xl p-6 text-red-700 text-sm">
              Could not load analytics. Ensure the backend is running at {API}.
            </div>
          )}
        </div>
      )}

      {/* ════════════════════════════════════════════════════════════════
          PREDICT TAB
      ════════════════════════════════════════════════════════════════ */}
      {tab === 'predict' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

          {/* Input form */}
          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
            <h2 className="font-semibold text-slate-700 mb-1">Case Details</h2>
            <p className="text-xs text-slate-400 mb-5">
              Fill in the case details. The Random Forest model predicts the likely outcome.
            </p>

            {/* Case type */}
            <div className="mb-4">
              <label className="block text-sm font-medium text-slate-600 mb-1.5">
                Case Type
              </label>
              <select
                value={form.case_type}
                onChange={e => setForm({ ...form, case_type: +e.target.value })}
                className="w-full border border-slate-200 rounded-xl px-3 py-2.5 text-sm
                  text-slate-800 focus:outline-none focus:ring-2 focus:ring-indigo-300"
              >
                {CASE_TYPES.map(ct => (
                  <option key={ct.value} value={ct.value}>{ct.label}</option>
                ))}
              </select>
            </div>

            {/* Evidence score */}
            <div className="mb-4">
              <label className="block text-sm font-medium text-slate-600 mb-1.5">
                Evidence Score
                <span className="ml-2 text-indigo-600 font-bold">{form.evidence_score} / 10</span>
              </label>
              <input
                type="range"
                min="1"
                max="10"
                value={form.evidence_score}
                onChange={e => setForm({ ...form, evidence_score: +e.target.value })}
                className="w-full accent-indigo-600"
              />
              <div className="flex justify-between text-xs text-slate-400 mt-1">
                <span>Weak (1)</span>
                <span>Strong (10)</span>
              </div>
            </div>

            {/* Witness count */}
            <div className="mb-4">
              <label className="block text-sm font-medium text-slate-600 mb-1.5">
                Number of Witnesses
              </label>
              <input
                type="number"
                min="0"
                max="10"
                value={form.witness_count}
                onChange={e => setForm({ ...form, witness_count: Math.min(10, Math.max(0, +e.target.value)) })}
                className="w-full border border-slate-200 rounded-xl px-3 py-2.5 text-sm
                  text-slate-800 focus:outline-none focus:ring-2 focus:ring-indigo-300"
              />
            </div>

            {/* Prior record */}
            <div className="mb-6">
              <label className="flex items-center gap-3 cursor-pointer">
                <input
                  type="checkbox"
                  checked={form.prior_record === 1}
                  onChange={e => setForm({ ...form, prior_record: e.target.checked ? 1 : 0 })}
                  className="w-4 h-4 rounded accent-indigo-600"
                />
                <span className="text-sm font-medium text-slate-600">
                  Defendant has prior criminal record
                </span>
              </label>
            </div>

            <button
              onClick={handlePredict}
              disabled={predLoading}
              className="w-full py-3 bg-indigo-600 text-white rounded-xl font-medium
                hover:bg-indigo-700 disabled:opacity-40 transition-colors"
            >
              {predLoading ? '⏳ Predicting...' : '⚡ Predict Case Outcome'}
            </button>

            {predError && (
              <div className="mt-3 p-3 bg-red-50 border border-red-200 rounded-xl text-red-700 text-sm">
                {predError}
              </div>
            )}
          </div>

          {/* Result panel */}
          <div>
            {!prediction ? (
              <div className="h-full flex items-center justify-center">
                <div className="text-center text-slate-300 py-16">
                  <div className="text-6xl mb-4">⚖</div>
                  <p className="font-medium text-slate-400">Fill in the form and click Predict</p>
                </div>
              </div>
            ) : (
              <div className={`rounded-2xl border p-6 ${OUTCOME_STYLE[prediction.outcome]?.bg} ${OUTCOME_STYLE[prediction.outcome]?.border}`}>

                {/* Outcome badge */}
                <div className="flex items-center justify-between mb-4">
                  <div>
                    <p className="text-xs font-medium uppercase tracking-wide text-slate-500 mb-1">
                      Predicted Outcome
                    </p>
                    <p className={`text-4xl font-bold ${OUTCOME_STYLE[prediction.outcome]?.text}`}>
                      {prediction.outcome}
                    </p>
                  </div>
                  <div className="text-right">
                    <p className="text-xs text-slate-500 mb-1">Confidence</p>
                    <p className={`text-3xl font-bold ${OUTCOME_STYLE[prediction.outcome]?.text}`}>
                      {prediction.confidence}
                    </p>
                  </div>
                </div>

                {/* Case type */}
                <p className="text-sm text-slate-600 mb-4">
                  Case: <span className="font-medium">{prediction.case_type_label}</span>
                  {' · '}Top factor: <span className="font-medium">{prediction.top_factor?.replace(/_/g, ' ')}</span>
                </p>

                {/* All class probabilities */}
                <div className="bg-white bg-opacity-60 rounded-xl p-4 mb-4">
                  <p className="text-xs font-medium text-slate-500 mb-3 uppercase tracking-wide">
                    All Probabilities
                  </p>
                  {Object.entries(prediction.probabilities || {}).map(([cls, pct]) => (
                    <div key={cls} className="flex items-center gap-3 mb-2">
                      <span className="text-sm text-slate-600 w-16">{cls}</span>
                      <div className="flex-1 bg-slate-100 rounded-full h-2">
                        <div
                          className={`h-2 rounded-full ${OUTCOME_STYLE[cls]?.bar || 'bg-slate-400'}`}
                          style={{ width: pct }}
                        />
                      </div>
                      <span className="text-sm font-medium text-slate-700 w-10 text-right">{pct}</span>
                    </div>
                  ))}
                </div>

                {/* Feature importance */}
                <div className="bg-white bg-opacity-60 rounded-xl p-4">
                  <p className="text-xs font-medium text-slate-500 mb-3 uppercase tracking-wide">
                    Feature Importance
                  </p>
                  {Object.entries(prediction.feature_importance || {}).map(([feat, imp]) => (
                    <div key={feat} className="mb-2">
                      <div className="flex justify-between text-xs text-slate-500 mb-1">
                        <span className="capitalize">{feat.replace(/_/g, ' ')}</span>
                        <span>{(imp * 100).toFixed(1)}%</span>
                      </div>
                      <div className="w-full bg-slate-100 rounded-full h-1.5">
                        <div
                          className="bg-indigo-500 h-1.5 rounded-full transition-all"
                          style={{ width: `${imp * 100}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

              </div>
            )}
          </div>

        </div>
      )}

    </div>
  );
}
