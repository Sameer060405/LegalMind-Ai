/**
 * Chat.jsx
 *
 * RESPONSIBILITY: RAG-powered question answering on uploaded documents.
 *
 * USER FLOW:
 *   1. Select an uploaded document from the dropdown
 *   2. Type a question about that document
 *   3. Click Ask → POST /ask → see answer + source chunks
 *
 * API CALLS:
 *   GET  /documents → populate the document selector
 *   POST /ask       → { doc_id, question } → { answer, sources }
 *
 * RAG EXPLAINED FOR INTERVIEWS:
 *   The backend embeds the question into a vector, finds the 4 most
 *   similar document chunks in ChromaDB, and sends those chunks as
 *   context to Gemini. The answer is grounded in the document —
 *   not from Gemini's training data. Sources prove this.
 */

import axios from 'axios';
import { useEffect, useState } from 'react';

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000';

export default function Chat() {
  const [docs,        setDocs]        = useState([]);
  const [selectedDoc, setSelectedDoc] = useState('');
  const [question,    setQuestion]    = useState('');
  const [answer,      setAnswer]      = useState(null);
  const [loading,     setLoading]     = useState(false);
  const [error,       setError]       = useState('');

  useEffect(() => {
    axios.get(`${API}/documents`)
      .then(r => {
        setDocs(r.data.documents || []);
        if (r.data.documents?.length > 0) {
          setSelectedDoc(r.data.documents[0].doc_id);
        }
      })
      .catch(() => {});
  }, []);

  async function handleAsk() {
    if (!selectedDoc || !question.trim() || loading) return;
    setLoading(true);
    setError('');
    setAnswer(null);

    try {
      const { data } = await axios.post(`${API}/ask`, {
        doc_id:   selectedDoc,
        question: question.trim(),
      });
      setAnswer(data);
    } catch (e) {
      setError(e.response?.data?.detail || 'Failed to get answer. Check your Gemini API key in .env.');
    } finally {
      setLoading(false);
    }
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) handleAsk();
  }

  const selectedDocName = docs.find(d => d.doc_id === selectedDoc)?.filename || '';

  return (
    <div>
      {/* ── Page header ──────────────────────────────────────────────── */}
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-slate-800">Ask Your Documents</h1>
        <p className="text-slate-500 mt-1">
          Ask any question about an uploaded document. Answers are grounded
          in the document content using RAG — not AI guesswork.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">

        {/* ── Left: Input panel ──────────────────────────────────────── */}
        <div className="lg:col-span-1">
          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">

            <h2 className="font-semibold text-slate-700 mb-4 text-sm uppercase tracking-wide">
              Settings
            </h2>

            {/* Document selector */}
            <label className="block mb-1.5 text-sm font-medium text-slate-600">
              Select Document
            </label>
            {docs.length === 0 ? (
              <div className="p-3 bg-amber-50 border border-amber-200 rounded-lg text-amber-700 text-sm">
                No documents yet.{' '}
                <a href="/" className="underline font-medium">Upload one first →</a>
              </div>
            ) : (
              <select
                value={selectedDoc}
                onChange={e => { setSelectedDoc(e.target.value); setAnswer(null); }}
                className="w-full border border-slate-200 rounded-lg px-3 py-2.5 text-sm
                  text-slate-800 bg-white focus:outline-none focus:ring-2 focus:ring-indigo-300"
              >
                {docs.map(doc => (
                  <option key={doc.doc_id} value={doc.doc_id}>
                    {doc.filename}
                  </option>
                ))}
              </select>
            )}

            {selectedDoc && (
              <div className="mt-3 p-3 bg-slate-50 rounded-lg text-xs text-slate-500">
                <span className="font-medium text-slate-600">
                  {docs.find(d => d.doc_id === selectedDoc)?.chunk_count}
                </span> chunks indexed ·{' '}
                <span className="font-medium text-slate-600">
                  {docs.find(d => d.doc_id === selectedDoc)?.char_count?.toLocaleString()}
                </span> characters
              </div>
            )}

            {/* Example questions */}
            <div className="mt-5">
              <p className="text-xs font-medium text-slate-500 mb-2 uppercase tracking-wide">
                Try asking
              </p>
              {[
                'What was the final verdict?',
                'What section was cited?',
                'Who are the parties involved?',
              ].map(q => (
                <button
                  key={q}
                  onClick={() => setQuestion(q)}
                  className="block w-full text-left text-xs text-indigo-600 hover:text-indigo-800
                    hover:bg-indigo-50 px-3 py-2 rounded-lg mb-1 transition-colors"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* ── Right: Question + Answer ────────────────────────────────── */}
        <div className="lg:col-span-2 flex flex-col gap-4">

          {/* Question input */}
          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
            <label className="block mb-2 text-sm font-medium text-slate-600">
              Your Question
            </label>
            <textarea
              value={question}
              onChange={e => setQuestion(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="e.g. What was the sentence given to the accused?"
              rows={3}
              className="w-full border border-slate-200 rounded-xl px-4 py-3 text-sm text-slate-800
                resize-none focus:outline-none focus:ring-2 focus:ring-indigo-300 placeholder:text-slate-300"
            />
            <div className="flex items-center justify-between mt-3">
              <p className="text-xs text-slate-400">Ctrl + Enter to submit</p>
              <button
                onClick={handleAsk}
                disabled={!selectedDoc || !question.trim() || loading}
                className="px-6 py-2.5 bg-indigo-600 text-white rounded-xl text-sm font-medium
                  hover:bg-indigo-700 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
              >
                {loading ? '⏳ Thinking...' : 'Ask →'}
              </button>
            </div>
          </div>

          {/* Error */}
          {error && (
            <div className="p-4 bg-red-50 border border-red-200 rounded-xl text-red-700 text-sm">
              ✗ {error}
            </div>
          )}

          {/* Loading skeleton */}
          {loading && (
            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
              <div className="animate-pulse space-y-3">
                <div className="h-3 bg-slate-100 rounded w-1/4" />
                <div className="h-3 bg-slate-100 rounded w-full" />
                <div className="h-3 bg-slate-100 rounded w-5/6" />
                <div className="h-3 bg-slate-100 rounded w-4/6" />
              </div>
            </div>
          )}

          {/* Answer */}
          {answer && !loading && (
            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">

              {/* Answer text */}
              <div className="flex items-start gap-3">
                <div className="w-8 h-8 bg-indigo-100 rounded-full flex items-center justify-center shrink-0 mt-0.5">
                  <span className="text-indigo-600 text-sm">⚖</span>
                </div>
                <div className="flex-1">
                  <p className="text-xs font-medium text-indigo-500 uppercase tracking-wide mb-2">
                    Answer · {selectedDocName}
                  </p>
                  <p className="text-slate-800 leading-relaxed">{answer.answer}</p>
                </div>
              </div>

              {/* Sources */}
              {answer.sources?.length > 0 && (
                <div className="mt-5 pt-5 border-t border-slate-100">
                  <p className="text-xs font-medium text-slate-500 uppercase tracking-wide mb-3">
                    Source Chunks ({answer.sources.length})
                  </p>
                  <div className="space-y-2">
                    {answer.sources.map((src, i) => (
                      <details key={i} className="bg-slate-50 rounded-xl">
                        <summary className="px-4 py-2.5 text-sm cursor-pointer text-slate-600 font-medium
                          list-none flex items-center justify-between hover:bg-slate-100 rounded-xl transition-colors">
                          <span>
                            Chunk {src.chunk_id}
                            <span className="text-slate-400 font-normal ml-2">· {src.filename}</span>
                          </span>
                          <span className="text-slate-400 text-xs">▼</span>
                        </summary>
                        <p className="px-4 pb-4 pt-2 text-xs text-slate-500 leading-relaxed border-t border-slate-200">
                          {src.preview}
                        </p>
                      </details>
                    ))}
                  </div>
                </div>
              )}

            </div>
          )}

        </div>
      </div>
    </div>
  );
}
