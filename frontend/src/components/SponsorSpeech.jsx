import {useEffect,useRef,useState} from "react";
import api,{IS_MOCK} from "../services/api";
export default function SponsorSpeech(){
 const audio=useRef(null), url=useRef(null), generation=useRef(0), [status,setStatus]=useState("");
 function stop(){generation.current++;audio.current?.pause();if(url.current)URL.revokeObjectURL(url.current);url.current=null;audio.current=null;}
 useEffect(()=>()=>stop(),[]);
 async function play(){stop();const g=generation.current;setStatus("Generating sponsor audio…");try{const blob=await api.sponsorSpeech();if(g!==generation.current)return;url.current=URL.createObjectURL(blob);audio.current=new Audio(url.current);await audio.current.play();if(g===generation.current)setStatus("ElevenLabs audio playing.");}catch{if(g===generation.current)setStatus("Sponsor audio unavailable. Use Speak report for browser narration.");}}
 if(IS_MOCK)return null;
 return <div><div className="actions"><button className="btn ghost" onClick={play}>ElevenLabs audio introduction</button><button className="btn ghost" onClick={()=>{stop();setStatus("Stopped.");}}>Stop sponsor audio</button></div><p role="status">{status}</p><small>Generic introduction only; no personal report data sent to ElevenLabs.</small></div>;
}
