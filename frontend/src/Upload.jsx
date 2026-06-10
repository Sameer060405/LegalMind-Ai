/**
 * Upload.jsx
 *
 * RESPONSIBILITY: Upload legal documents (PDF/TXT) and display upload history.
 *
 * USER FLOW:
 *   1. Drag & drop a file OR click the zone to open file picker
 *   2. Click "Upload Document" → POST /upload with FormData
 *   3. See processing result: chunk count, character count, file size
 *   4. Document appears in the "Uploaded Documents" table below
 *
 * API CALLS:
 *   GET  /documents → populate the document table on page load
 *   POST /upload    → process the selected file
 *
 * KEY CONCEPTS:
 *   - useRef: access the hidden <input type="file"> imperatively
 *   - FormData: browser API for multipart/form-data requests
 *   - Axios automatically sets the correct Content-Type boundary for FormData
 *   - Drag events: onDragOver (must preventDefault to allow drop),
 *     onDragLeave, onDrop
 */

import axios from 'axios';
import { useEffect, useRef, useState } from 'react';

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000';

export default function Upload() {
  const [file,      setFile]      = useState(null);
  const [dragging,  setDragging]  = useState(false);
  const [uploading, setUploading] = useState(false);
  const [result,    setResult]    = useState(null);
  const [error,     setError]     = useState('');
  const [docs,      setDocs]      = useState([]);

  const fileInputRef = useRef(null);

  // Load document list on mount
  useEffect(() => { fetchDocs(); }, []);

  async function fetchDocs() {
    try {
      const { data } = await axios.get(`${API}/documents`);
      setDocs(data.documents || []);
    } catch {
      // Non-fatal — table just stays empty
    }
  }

  async function handleUpload() {
    if (!file || uploading) return;
    setUploading(true);
    setError('');
    setResult(null);

    try {
      const fd = new FormData();
      fd.append('file', file);
      const { data } = await axios.post(`${API}/upload`, fd);
      setResult(data);
      setFile(null);
      await fetchDocs();
    } catch (e) {
      setError(e.response?.data?.detail || 'Upload failed. Check the server is running.');
    } finally {
      setUploading(false);
    }
  }

  function handleDrop(e) {
    e.preventDefault();
    setDragging(false);
    const dropped = e.dataTransfer.files[0];
    if (dropped) setFile(dropped);
  }

  return (
    <div>
      {/* ── Page header ──────────────────────────────────────────────── */}
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-slate-800">Upload Legal Documents</h1>
        <p className="text-slate-500 mt-1">
          Upload a PDF or TXT file. The system will extract, clean, and chunk the text
          for AI-powered question answering.
        </p>
      </div>

      {/* ── Upload card ──────────────────────────────────────────────── */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6 mb-6">

        {/* Dropzone */}
        <div
          className={`border-2 border-dashed rounded-xl p-10 text-center cursor-pointer
            transition-colors select-none ${
              dragging
                ? 'border-indigo-400 bg-indigo-50'
                : 'border-slate-200 hover:border-indigo-300 hover:bg-slate-50'
            }`}
          onClick={() => fileInputRef.current.click()}
          onDragOver={e => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
        >
          <div className="text-5xl mb-3">📄</div>
          <p className="font-medium text-slate-700">
            Drop your PDF or TXT file here
          </p>
          <p className="text-slate-400 text-sm mt-1">or click to browse</p>

          {file && (
            <div className="mt-4 inline-flex items-center gap-2 bg-indigo-50 text-indigo-700
              px-3 py-1.5 rounded-full text-sm font-medium">
              <span>📎</span>
              <span>{file.name}</span>
              <span className="text-indigo-400">
                ({(file.size / 1024).toFixed(0)} KB)
              </span>
            </div>
          )}

          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.txt"
            className="hidden"
            onChange={e => setFile(e.target.files[0] || null)}
          />
        </div>

        {/* Upload button */}
        <button
          onClick={handleUpload}
          disabled={!file || uploading}
          className="mt-4 w-full py-3 bg-indigo-600 text-white rounded-xl font-medium
            hover:bg-indigo-700 active:bg-indigo-800 disabled:opacity-40
            disabled:cursor-not-allowed transition-colors"
        >
          {uploading ? '⏳ Processing...' : 'Upload Document'}
        </button>

        {/* Error */}
        {error && (
          <div className="mt-4 p-4 bg-red-50 border border-red-200 rounded-xl text-red-700 text-sm">
            ✗ {error}
          </div>
        )}

        {/* Success result */}
        {result && (
          <div className="mt-4 p-4 bg-green-50 border border-green-200 rounded-xl">
            <p className="font-medium text-green-700 mb-3">
              ✓ {result.message}
            </p>
            <div className="grid grid-cols-3 gap-3">
              {[
                { label: 'Chunks',     value: result.chunk_count },
                { label: 'Characters', value: result.char_count?.toLocaleString() },
                { label: 'File Size',  value: result.file_size },
              ].map(stat => (
                <div key={stat.label} className="bg-white rounded-lg p-3 text-center border border-green-100">
                  <p className="text-xs text-slate-500">{stat.label}</p>
                  <p className="font-bold text-slate-800 mt-0.5">{stat.value}</p>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* ── Document history table ────────────────────────────────────── */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
        <h2 className="font-semibold text-slate-800 mb-4">
          Uploaded Documents
          <span className="ml-2 text-sm font-normal text-slate-400">
            ({docs.length} total)
          </span>
        </h2>

        {docs.length === 0 ? (
          <p className="text-slate-400 text-sm text-center py-8">
            No documents uploaded yet.
          </p>
        ) : (
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-100">
                {['Filename', 'Type', 'Chunks', 'Chars', 'Uploaded'].map(h => (
                  <th key={h} className="text-left pb-3 text-slate-500 font-medium text-xs uppercase tracking-wide">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {docs.map(doc => (
                <tr key={doc.doc_id} className="border-b border-slate-50 hover:bg-slate-50 transition-colors">
                  <td className="py-3 text-slate-800 font-medium max-w-xs truncate">
                    {doc.filename}
                  </td>
                  <td className="py-3">
                    <span className={`px-2.5 py-0.5 rounded-full text-xs font-medium ${
                      doc.file_type === 'pdf'
                        ? 'bg-red-50 text-red-600'
                        : 'bg-sky-50 text-sky-600'
                    }`}>
                      {doc.file_type?.toUpperCase()}
                    </span>
                  </td>
                  <td className="py-3 text-slate-600">{doc.chunk_count}</td>
                  <td className="py-3 text-slate-500">{doc.char_count?.toLocaleString()}</td>
                  <td className="py-3 text-slate-400 text-xs">
                    {doc.uploaded_at?.split(' ')[0] || '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
