/**
 * App.jsx
 *
 * RESPONSIBILITY: Application shell — routing + persistent navbar.
 * All 3 pages render inside this layout.
 *
 * ROUTING:
 *   /            → Upload page (default)
 *   /chat        → Chat / RAG Q&A page
 *   /dashboard   → Analytics + Prediction page
 *
 * WHY NavLink OVER Link?
 *   NavLink receives an `isActive` boolean from React Router based on
 *   the current URL. We use it to apply different styles to the active
 *   nav item — no manual state tracking needed.
 */

import { BrowserRouter, NavLink, Route, Routes } from 'react-router-dom';
import Chat      from './Chat';
import Dashboard from './Dashboard';
import Upload    from './Upload';

const NAV_ITEMS = [
  { to: '/',          label: 'Upload',    end: true },
  { to: '/chat',      label: 'Chat'              },
  { to: '/dashboard', label: 'Dashboard'         },
];

export default function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-slate-50 flex flex-col">

        {/* ── Navbar ───────────────────────────────────────────────────── */}
        <nav className="bg-white border-b border-slate-200 sticky top-0 z-50">
          <div className="max-w-5xl mx-auto px-6 h-16 flex items-center justify-between">

            {/* Logo */}
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 bg-indigo-600 rounded-lg flex items-center justify-center">
                <span className="text-white text-sm font-bold">⚖</span>
              </div>
              <span className="font-bold text-slate-800 text-lg tracking-tight">
                LegalMind AI
              </span>
            </div>

            {/* Nav links */}
            <div className="flex items-center gap-1">
              {NAV_ITEMS.map(({ to, label, end }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={end}
                  className={({ isActive }) =>
                    `px-4 py-2 rounded-lg text-sm font-medium transition-colors ${
                      isActive
                        ? 'bg-indigo-50 text-indigo-600'
                        : 'text-slate-500 hover:text-slate-800 hover:bg-slate-50'
                    }`
                  }
                >
                  {label}
                </NavLink>
              ))}
            </div>

          </div>
        </nav>

        {/* ── Page content ─────────────────────────────────────────────── */}
        <main className="flex-1 max-w-5xl mx-auto w-full px-6 py-8">
          <Routes>
            <Route path="/"          element={<Upload />}    />
            <Route path="/chat"      element={<Chat />}      />
            <Route path="/dashboard" element={<Dashboard />} />
          </Routes>
        </main>

        {/* ── Footer ───────────────────────────────────────────────────── */}
        <footer className="border-t border-slate-100 py-4 text-center text-xs text-slate-400">
          LegalMind AI — Portfolio Project · FastAPI + React + Gemini + ChromaDB
        </footer>

      </div>
    </BrowserRouter>
  );
}
