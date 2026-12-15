import { useEffect, useState } from "react";
import api, { IS_MOCK } from "../services/api";

export default function Research() {
  const [names,setNames]=useState([]), [samples,setSamples]=useState([]);
  const [values,setValues]=useState({}), [label,setLabel]=useState(null);
  const [result,setResult]=useState(null), [error,setError]=useState("");
  const [busy,setBusy]=useState(false), [advanced,setAdvanced]=useState(false);
  useEffect(()=>{
    if(IS_MOCK) return;
    api.researchSchema().then(x=>setNames(x.features)).catch(e=>setError(e.message));
    api.researchSamples().then(x=>setSamples(x.samples)).catch(e=>setError(e.message));
  },[]);
  const valid=names.length===22 && names.every(n=>values[n]!==undefined && String(values[n]).trim()!=="" && Number.isFinite(Number(values[n])));
  function load(sample){setValues(sample.features);setLabel(sample.label);setResult(null);setError("");}
  async function run(){
    if(!valid || busy) return;
    setBusy(true);setError("");setResult(null);
    try {setResult(await api.researchPredict(Object.fromEntries(names.map(n=>[n,Number(values[n])]))));}
    catch(e){setError(e.message);}finally{setBusy(false);}
  }
  return <section className="research-lab">
    <div className="card"><div className="eyebrow">EXPERIMENTAL RESEARCH</div><h1>Research laboratory</h1>
      <p>Explore a voice-feature classifier using compatible pre-extracted measurements. Not a diagnosis or disease probability.</p>
      <div className="grid3" style={{marginTop:16}}>{[["Architecture","RBF SVM"],["Input features","22"],["Dataset recordings","195"]].map(([k,v])=><div className="card" key={k}><span className="lbl">{k}</span><h2 style={{margin:"6px 0"}}>{v}</h2></div>)}</div>
    </div>
    {IS_MOCK?<div className="card">Real backend required.</div>:<>
      <div className="card"><h2 style={{marginTop:0}}>1. Select research input</h2>
        <p>Original dataset examples may have been used in training. They are not independent validation.</p>
        <div className="research-actions">{samples.map(s=><button key={s.label} disabled={busy} className="btn ghost" onClick={()=>load(s)}>{s.label===0?"Load control reference":"Load Parkinson’s reference"}</button>)}<button disabled={busy} className="btn ghost" onClick={()=>{setValues({});setLabel(null);setResult(null);setAdvanced(true);}}>Custom input</button></div>
        <p>{label===null?"Custom or unselected input":`Original dataset class: ${label===0?"Control (0)":"Parkinson’s (1)"}`}</p>
        <button className="btn ghost" disabled={busy} onClick={()=>setAdvanced(!advanced)}>{advanced?"Hide":"Show"} acoustic features</button>
        {advanced&&<div className="research-fields">{names.map(n=><label key={n}>{n}<input type="number" step="any" disabled={busy} value={values[n]??""} onChange={e=>{setValues(v=>({...v,[n]:e.target.value}));setLabel(null);setResult(null);}}/></label>)}</div>}
        <div className="research-actions"><button className="btn" disabled={!valid||busy} onClick={run}>{busy?"Running…":"Run research inference"}</button></div>
        {!valid&&<p>Select a reference or enter all 22 finite numeric values.</p>}{error&&<p role="alert">{error}</p>}
      </div>
      {result&&<div className="card" aria-live="polite"><h2 style={{marginTop:0}}>2. Research result</h2><h2>{result.classification}</h2><p>Predicted class: {result.prediction}</p><p>Decision score: {result.decision_score} (not probability)</p>{label!==null&&<p>Original dataset class: {label}. {result.prediction===label?"Matches":"Does not match"} this reference label.</p>}<p>{result.clinical_status}</p></div>}
    </>}
    <div className="card"><p>Source: Little, M. (2007). Parkinsons [Dataset], UCI Machine Learning Repository. <a href="https://doi.org/10.24432/C59C74" style={{color:"var(--orange)"}}>DOI 10.24432/C59C74</a>. CC BY 4.0. Reference features selected from the original CSV; identifiers omitted.</p></div>
  </section>;
}
