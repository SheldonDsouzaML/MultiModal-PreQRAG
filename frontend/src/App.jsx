import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity, ArrowRight, ArrowUp, BookOpen, Check, CheckCircle2, ChevronDown,
  CircleHelp, Clock3, Command, FileImage, FilePlus2, FileText, Fingerprint,
  FolderOpen, Gauge, Image, KeyRound, Layers3, LoaderCircle, LockKeyhole,
  Menu, MessageSquareText, Network, Plus, Search, Settings2, ShieldCheck,
  Sparkles, Trash2, UploadCloud, X, Zap
} from "lucide-react";

async function api(path, init = {}, apiKey = "") {
  const headers = new Headers(init.headers || {});
  if (apiKey) headers.set("Authorization", "Bearer " + apiKey);
  const response = await fetch(path, { ...init, headers });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || "The request could not be completed.");
  }
  return response.json();
}
const pretty = (key) => key.replaceAll("_", " ");
const value = (item) => typeof item === "object" ? JSON.stringify(item) : String(item);

function Metric({ icon: Icon, label, value: metricValue, tone = "" }) {
  return <div className="metric"><span className={"metric-icon " + tone}><Icon size={16}/></span><div><small>{label}</small><b>{metricValue}</b></div></div>;
}
function Status({ children, tone = "neutral" }) {
  return <span className={"status status-" + tone}><i/>{children}</span>;
}
function AssetImage({ src, alt, apiKey, className }) {
  const [objectUrl, setObjectUrl] = useState("");
  useEffect(() => {
    let active = true;
    let generatedUrl = "";
    const headers = apiKey ? { Authorization: "Bearer " + apiKey } : {};
    fetch(src, { headers }).then((response) => {
      if (!response.ok) throw new Error("Asset unavailable");
      return response.blob();
    }).then((blob) => {
      generatedUrl = URL.createObjectURL(blob);
      if (active) setObjectUrl(generatedUrl);
    }).catch(() => { if (active) setObjectUrl(""); });
    return () => {
      active = false;
      if (generatedUrl) URL.revokeObjectURL(generatedUrl);
    };
  }, [src, apiKey]);
  return objectUrl ? <img className={className} src={objectUrl} alt={alt}/> : null;
}

export default function App() {
  const [docs, setDocs] = useState([]);
  const [selected, setSelected] = useState([]);
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [health, setHealth] = useState(null);
  const [active, setActive] = useState(null);
  const [topK, setTopK] = useState(5);
  const [apiKey, setApiKey] = useState("");
  const [showSettings, setShowSettings] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [mobileNav, setMobileNav] = useState(false);
  const input = useRef(null);

  const refresh = async () => {
    const data = await api("/api/v1/documents", {}, apiKey);
    setDocs(data.documents || []);
  };
  const refreshHealth = async () => {
    try { setHealth(await api("/api/v1/health")); }
    catch { setHealth({ status: "offline", capabilities: {} }); }
  };
  useEffect(() => { refreshHealth(); }, []);
  useEffect(() => {
    setError("");
    refresh().catch((e) => setError(e.message));
  }, [apiKey]);

  const capabilities = health?.capabilities || {};
  const selectedCount = selected.length;
  const totalChunks = useMemo(() => docs.reduce((sum, doc) => sum + (doc.chunk_count || 0), 0), [docs]);

  const upload = async (files) => {
    const file = files?.[0];
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Please select a PDF document.");
      return;
    }
    setUploading(true); setError("");
    try {
      const form = new FormData(); form.append("file", file);
      const document = await api("/api/v1/documents", { method: "POST", body: form }, apiKey);
      await refresh();
      setSelected((current) => [...new Set([...current, document.document_id])]);
      setResult(null);
    } catch (e) { setError(e.message || "Upload failed."); }
    finally { setUploading(false); if (input.current) input.current.value = ""; }
  };
  const remove = async (id) => {
    try {
      await api("/api/v1/documents/" + id, { method: "DELETE" }, apiKey);
      setSelected((current) => current.filter((value) => value !== id));
      await refresh();
      if (result) setResult(null);
    } catch (e) { setError(e.message); }
  };
  const ask = async (event) => {
    event.preventDefault();
    if (question.trim().length < 3 || busy) return;
    setBusy(true); setError(""); setResult(null);
    try {
      setResult(await api("/api/v1/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: question.trim(),
          document_ids: selectedCount ? selected : null,
          top_k: Number(topK)
        })
      }, apiKey));
    } catch (e) { setError(e.message || "Query failed."); }
    finally { setBusy(false); }
  };
  const reset = () => { setQuestion(""); setResult(null); setError(""); };
  const trace = result?.retrieval_trace || {};
  const verification = result?.claim_verification || {};

  return <div className="app-shell">
    <aside className={"sidebar " + (mobileNav ? "sidebar-open" : "")}>
      <div className="brand">
        <div className="brand-mark"><Command size={19}/><span/></div>
        <div><b>PREQ<span>RAG</span></b><small>RESEARCH INTELLIGENCE</small></div>
        <button className="mobile-close icon-button" onClick={() => setMobileNav(false)}><X size={18}/></button>
      </div>
      <button className="new-query" onClick={reset}><Plus size={16}/> New research session</button>
      <div className="sidebar-section">
        <div className="sidebar-heading"><span>DOCUMENT LIBRARY</span><span>{docs.length.toString().padStart(2, "0")}</span></div>
        <div className="library-list">
          {docs.length === 0 ? <div className="library-empty"><FolderOpen size={22}/><b>No documents yet</b><span>Upload research papers to start building your library.</span></div> :
            docs.map((doc) => <div className="library-item" key={doc.document_id}>
              <label title={doc.filename}>
                <input type="checkbox" checked={selected.includes(doc.document_id)} onChange={() => setSelected((current) => current.includes(doc.document_id) ? current.filter((id) => id !== doc.document_id) : [...current, doc.document_id])}/>
                <span className="file-icon"><FileText size={15}/></span>
                <span className="file-meta"><b>{doc.filename}</b><small>{doc.page_count} pages · {doc.chunk_count} passages</small></span>
              </label>
              <button className="icon-button delete-button" title="Delete document" onClick={() => remove(doc.document_id)}><Trash2 size={14}/></button>
            </div>)}
        </div>
      </div>
      <div className="sidebar-bottom">
        <div className="local-card"><div className="local-icon"><LockKeyhole size={16}/></div><div><b>Local-first workspace</b><small>Your documents stay in your configured storage.</small></div></div>
        <div className="sidebar-foot"><span className="online-dot"/><span>API {health?.status === "ok" ? "CONNECTED" : "CHECKING"}</span><button className="icon-button" onClick={() => setShowSettings(!showSettings)} title="Settings"><Settings2 size={15}/></button></div>
      </div>
    </aside>
    {mobileNav && <button className="nav-scrim" onClick={() => setMobileNav(false)} aria-label="Close navigation"/>}
    <main className="main-panel">
      <header className="topbar">
        <div className="crumbs"><button className="icon-button mobile-menu" onClick={() => setMobileNav(true)}><Menu size={19}/></button><span>Workspace</span><span className="crumb-slash">/</span><b>Research assistant</b></div>
        <div className="top-actions">
          <Status tone={health?.status === "ok" ? "success" : "warning"}>{health?.status === "ok" ? "SYSTEM OPERATIONAL" : "CONNECTING"}</Status>
          <button className="settings-button" onClick={() => setShowSettings(!showSettings)}><Settings2 size={15}/> Settings</button>
        </div>
      </header>

      {showSettings && <section className="settings-panel">
        <div><KeyRound size={17}/><div><b>API access key</b><small>Only needed if API_KEY is configured on the backend. Kept in this tab's memory.</small></div></div>
        <input type="password" value={apiKey} onChange={(e) => setApiKey(e.target.value)} placeholder="Paste Bearer API key (optional)"/>
        <button className="icon-button" onClick={() => setShowSettings(false)}><X size={17}/></button>
      </section>}

      <div className="page-content">
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow"><span/> MULTIMODAL DOCUMENT INTELLIGENCE</div>
            <h1>Research, with<br/><em>evidence in focus.</em></h1>
            <p>Ask questions across your PDF collection. PreQRAG plans the search, retrieves relevant passages and figures, and makes every source inspectable.</p>
            <div className="hero-tags"><span><Zap size={13}/> Adaptive retrieval</span><span><Layers3 size={13}/> Text + visual search</span><span><ShieldCheck size={13}/> Evidence tracing</span></div>
          </div>
          <div className="hero-art" aria-hidden="true">
            <div className="orb orb-one"/><div className="orb orb-two"/>
            <div className="art-ring ring-one"/><div className="art-ring ring-two"/>
            <div className="art-core"><Network size={38}/></div>
            <div className="art-node node-a"><FileText size={15}/></div><div className="art-node node-b"><Image size={15}/></div><div className="art-node node-c"><Search size={15}/></div>
          </div>
        </section>

        <section className="overview-grid">
          <Metric icon={BookOpen} label="Indexed documents" value={docs.length}/>
          <Metric icon={Layers3} label="Evidence passages" value={totalChunks}/>
          <Metric icon={Image} label="Native visual search" value={capabilities.native_visual_retrieval ? "Enabled" : "Optional"} tone="violet"/>
          <Metric icon={Fingerprint} label="Claim verification" value={capabilities.claim_verification ? "NLI active" : "Citation checks"} tone="mint"/>
        </section>

        <section className="work-grid">
          <div className="primary-column">
            <section className={"upload-card " + (dragging ? "upload-dragging" : "")}
              onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => { e.preventDefault(); setDragging(false); upload(e.dataTransfer.files); }}>
              <div className="upload-symbol"><UploadCloud size={21}/></div>
              <div className="upload-copy"><b>Bring your research into Compass</b><small>PDF files · Extract text, tables, captions and figures</small></div>
              <input ref={input} hidden type="file" accept=".pdf,application/pdf" onChange={(e) => upload(e.target.files)}/>
              <button className="secondary-button" disabled={uploading} onClick={() => input.current?.click()}>{uploading ? <LoaderCircle className="spin" size={15}/> : <FilePlus2 size={15}/>} {uploading ? "Indexing document" : "Add documents"}</button>
            </section>

            <form className="composer" onSubmit={ask}>
              <div className="composer-top"><div className="composer-label"><Sparkles size={15}/> ASK YOUR RESEARCH LIBRARY</div><span className="kbd-hint">ENTER TO SEARCH · SHIFT + ENTER FOR NEW LINE</span></div>
              <textarea value={question} onChange={(e) => setQuestion(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); e.currentTarget.form.requestSubmit(); } }} placeholder="What are the key differences between the proposed architectures, and what evidence supports each claim?" rows={4}/>
              <div className="composer-bottom">
                <div className="scope-select"><BookOpen size={14}/><span>{selectedCount ? selectedCount + " selected documents" : "Entire document library"}</span><ChevronDown size={13}/></div>
                <div className="composer-controls"><label>Evidence <select value={topK} onChange={(e) => setTopK(e.target.value)}><option value={3}>Top 3</option><option value={5}>Top 5</option><option value={8}>Top 8</option><option value={10}>Top 10</option></select></label><button className="ask-button" disabled={busy || question.trim().length < 3}>{busy ? <LoaderCircle className="spin" size={16}/> : <ArrowUp size={16}/>} {busy ? "Searching..." : "Ask Compass"}</button></div>
              </div>
            </form>

            {error && <div className="error-banner"><CircleHelp size={17}/><span>{error}</span><button className="icon-button" onClick={() => setError("")}><X size={16}/></button></div>}
            {busy && <div className="progress-panel"><div className="progress-spinner"><LoaderCircle className="spin" size={22}/></div><div><b>Following the evidence trail</b><small>Planning queries · Searching passages and visual evidence · Ranking results</small></div></div>}

            {result && <section className="results">
              <div className="results-heading"><div><div className="eyebrow">— ANALYSIS COMPLETE</div><h2>Research response</h2></div><button className="secondary-button" onClick={() => setResult(null)}>Clear response <X size={14}/></button></div>
              <article className="answer-card">
                <div className="answer-card-head"><div className="answer-mark"><Sparkles size={15}/></div><div><b>Generated synthesis</b><small>{result.generation_mode}</small></div><Status tone={verification.abstained || verification.verification_mode !== "nli_cross_encoder" ? "warning" : "success"}>{verification.abstained ? "ABSTAINED" : verification.verification_mode === "nli_cross_encoder" ? "NLI REVIEW" : verification.verification_mode === "not_applicable_no_evidence" ? "NO EVIDENCE" : "CITATIONS LINKED"}</Status></div>
                <p className="answer-text">{result.answer}</p>
                {verification.claims?.length > 0 && <div className="claims">
                  <div className="claims-title"><ShieldCheck size={14}/> CLAIM-LEVEL REVIEW <span>{verification.claim_count} claims</span></div>
                  {verification.claims.map((claim, index) => <div className="claim-row" key={index}><span className={"claim-state state-" + claim.status}>{claim.status.replaceAll("_", " ")}</span><p>{claim.claim}</p>{claim.citation_ids?.length > 0 && <small>{claim.citation_ids.length} source(s)</small>}</div>)}
                </div>}
              </article>

              <div className="evidence-heading"><div><h3>Evidence retrieved</h3><small>Open a passage to inspect its full context and source metadata.</small></div><span>{result.evidence.length} SOURCES</span></div>
              <div className="evidence-grid">{result.evidence.map((item) => <button className="evidence-card" key={item.chunk_id} onClick={() => setActive(item)}>
                <div className="evidence-meta"><span className="modality-icon">{item.modality === "image" ? <FileImage size={14}/> : item.modality === "table" ? <Layers3 size={14}/> : <FileText size={14}/>}</span><b>{item.filename}</b><span className="page-pill">PAGE {item.page_number}</span></div>
                {item.asset_url && <AssetImage className="evidence-image" src={item.asset_url} apiKey={apiKey} alt={"Visual evidence from " + item.filename + ", page " + item.page_number}/>}
                <p>{item.text}</p><div className="evidence-bottom"><span>Score {Number(item.score).toFixed(4)}</span><span>Inspect source <ArrowRight size={13}/></span></div>
              </button>)}</div>

              <details className="trace-panel"><summary><div><Activity size={16}/><b>Retrieval & verification trace</b><small>Inspect how Compass reached this response</small></div><ChevronDown size={16}/></summary>
                <div className="trace-grid">{Object.entries(trace).map(([key, val]) => <div key={key}><small>{pretty(key)}</small><b>{value(val)}</b></div>)}</div>
                <div className="trace-grid verification-trace">{Object.entries(verification).filter(([key]) => key !== "claims").map(([key, val]) => <div key={key}><small>{pretty(key)}</small><b>{value(val)}</b></div>)}</div>
              </details>
            </section>}

            {!result && !busy && <section className="suggestions"><div className="suggestions-title"><MessageSquareText size={15}/> TRY A RESEARCH QUESTION</div><div className="suggestion-grid">
              {[
                "Summarise the central contribution and limitations of this paper.",
                "Compare the methods and results across the selected papers.",
                "Find figures or tables that support the main experimental claims."
              ].map((suggestion) => <button key={suggestion} onClick={() => setQuestion(suggestion)}>{suggestion}<ArrowRight size={14}/></button>)}
            </div></section>}
          </div>

          <aside className="right-rail">
            <section className="rail-card"><div className="rail-title"><Gauge size={16}/><b>System capabilities</b></div>
              <div className="capability-row"><span>Adaptive query planning</span><Status tone="success">ACTIVE</Status></div>
              <div className="capability-row"><span>Hybrid text retrieval</span><Status tone="success">ACTIVE</Status></div>
              <div className="capability-row"><span>Native image-text search</span><Status tone={capabilities.native_visual_retrieval ? "success" : "neutral"}>{capabilities.native_visual_retrieval ? "ACTIVE" : "OPTIONAL"}</Status></div>
              <div className="capability-row"><span>Cross-encoder reranking</span><Status tone={capabilities.cross_encoder_reranking ? "success" : "neutral"}>{capabilities.cross_encoder_reranking ? "ACTIVE" : "OPTIONAL"}</Status></div>
              <div className="capability-row"><span>Semantic claim verification</span><Status tone={capabilities.claim_verification ? "success" : "neutral"}>{capabilities.claim_verification ? "ACTIVE" : "OPTIONAL"}</Status></div>
            </section>
            <section className="rail-card research-card"><div className="rail-title"><Network size={16}/><b>Research pipeline</b></div>
              <div className="pipeline">
                <div><span>01</span><p><b>Understand</b><small>Classify and rewrite the query</small></p></div>
                <div><span>02</span><p><b>Retrieve</b><small>Search text, tables and visual vectors</small></p></div>
                <div><span>03</span><p><b>Connect</b><small>Fuse results and rank evidence</small></p></div>
                <div><span>04</span><p><b>Verify</b><small>Check citations and claim support</small></p></div>
                <div><span>05</span><p><b>Respond</b><small>Answer or abstain when uncertain</small></p></div>
              </div>
            </section>
            <section className="rail-note"><ShieldCheck size={17}/><div><b>Evidence over confidence</b><p>Generated text is not automatically factual. Inspect the linked passages and claim checks before relying on a conclusion.</p></div></section>
          </aside>
        </section>
        <footer className="app-footer"><span>PREQRAG · MULTIMODAL DOCUMENT INTELLIGENCE</span><span>LOCAL-FIRST RESEARCH WORKSPACE</span></footer>
      </div>
    </main>

    {active && <div className="modal-backdrop" onClick={() => setActive(null)}><section className="source-modal" onClick={(e) => e.stopPropagation()}>
      <button className="modal-close icon-button" onClick={() => setActive(null)}><X size={18}/></button>
      <div className="eyebrow">— SOURCE EVIDENCE</div><h2>{active.filename}</h2><div className="source-meta"><span>PAGE {active.page_number}</span><span>{active.modality}</span><span>Chunk {active.chunk_id.slice(0, 8)}</span></div>
      {active.asset_url && <AssetImage className="modal-image" src={active.asset_url} apiKey={apiKey} alt="Extracted document figure"/>}
      <p>{active.text}</p>
      <details><summary>Extraction metadata</summary><pre>{JSON.stringify(active.metadata, null, 2)}</pre></details>
    </section></div>}
  </div>;
}
