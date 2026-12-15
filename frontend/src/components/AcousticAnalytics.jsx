import { useEffect, useState } from "react";
import api, { IS_MOCK } from "../services/api";
export default function AcousticAnalytics() {
  const [task, setTask] = useState("reading"), [data, setData] = useState(null), [error, setError] = useState("");
  useEffect(() => { if (IS_MOCK) return; let active = true; setData(null); setError(""); (task === "demo" ? api.demoHistory() : api.analytics(task)).then(v => active && setData(v)).catch(e => active && setError(e.message)); return () => { active = false; }; }, [task]);
  if (IS_MOCK) return null;
  return <section className="card"><h2>Acoustic history</h2><select value={task} onChange={e => setTask(e.target.value)}><option value="demo">Synthetic demo history</option><option value="reading">Reading</option><option value="sustained_vowel">Sustained vowel</option></select>
  {error && <p>{error}</p>}{data && <><p>{data.synthetic ? "SIMULATED DATA — not your recordings. " : ""}{data.recording_count} quality-passing recordings. {data.reference_method}.</p><div style={{overflowX:"auto"}}><table><thead><tr><th>Feature</th>{data.timestamps.map((t,i)=><th key={i}>{t.slice(5,10)}</th>)}</tr></thead><tbody>{Object.entries(data.heatmap).map(([k,vs])=><tr key={k}><th>{k}</th>{vs.map((v,i)=><td key={i} style={{background:v==null?"transparent":`rgba(220,120,30,${Math.min(Math.abs(v)/5,0.8)})`,padding:6}}>{v==null?"—":v.toFixed(1)}</td>)}</tr>)}</tbody></table></div><h3>Experimental next-day acoustic estimates</h3>{Object.entries(data.forecasts).map(([k,v])=><p key={k}>{k}: {v.status==="experimental"?`${v.value} (${v.date})`:v.status.replaceAll("_"," ")}</p>)}<small>{data.disclaimer}</small></>}</section>;
}
