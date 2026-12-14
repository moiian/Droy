import { randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, appendFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { isAgentLoopRequest, CONTEXT_WINDOW_EXCEEDED_CODE } from '@deepseek-ai/dsh-llm';
import { retirePlannerSnapshots } from './planner-snapshots.mjs';

// Deliberately an estimate, not a provider tokenizer. The DSH meter's
// chars/4 heuristic underprices CJK; use a separate conservative text check.
export function textEstimate(text='') {
  let ascii=0,other=0;
  for(const c of String(text)) {
    if(c.codePointAt(0)<128)ascii++;
    else other+=c.codePointAt(0)>0xffff?2:1;
  }
  return Math.ceil(ascii/3)+other;
}
export const jsonEstimate=value=>textEstimate(JSON.stringify(value)??'');
export const smallWindow=window=>Number.isSafeInteger(window)&&window>0&&window<=32768;
export const historyBudget=window=>smallWindow(window)?Math.max(512,Math.floor((window-2048)*0.4)):undefined;
export function smallWindowControls(controls,info,kind='planner') {
  if(!smallWindow(info?.context?.contextWindow)||!['planner','replyer','conversation-summary'].includes(kind))return controls;
  const limit=kind==='conversation-summary'?1024:2048;
  return {...controls,maxTokens:Math.min(controls.maxTokens??info.defaultMaxTokens??limit,limit)};
}
export function requestStats(request) {
  let estimatedInput=textEstimate(request.system??'')+16,images=0,toolResults=0,toolCalls=0,snapshots=0,snapshotTokens=0;
  for(const m of request.messages??[]) {
    let cost=8;
    for(const block of m.content??[]) {
      if(block.type==='image'){images++;continue;}
      if(block.type==='tool-call')toolCalls++;
      cost+=8+textEstimate(typeof block.text==='string'?block.text:JSON.stringify(block));
    }
    if(m.role==='tool')toolResults++;
    if(m.source?.kind==='runtime-context'&&m.source.sections?.some(s=>s.name==='droy:shared-conversation')){snapshots++;snapshotTokens+=cost;}
    estimatedInput+=cost;
  }
  estimatedInput+=request.tools?.length?jsonEstimate(request.tools):0;
  return {estimatedInput,images,toolResults,toolCalls,snapshots,snapshotTokens};
}
export const hardPressure=(window,cap,estimate)=>smallWindow(window)&&Number.isSafeInteger(cap)&&estimate+cap+256>window;
export const pressureThreshold=(window,cap)=>Math.floor(Math.min(window*0.8,window-cap-4096));

// Only successful chat delivery is represented by a receipt on the Planner
// surface. The durable chat and reply() result keep the exact visible text.
export function chatReplyReceipt(value) {
  if(value?.delivered!==true||!Array.isArray(value.parts))return value;
  const {text,parts,notification,...rest}=value;
  return {...rest,parts:parts.map(({messageId,type,stickerId})=>({messageId,type,...(stickerId?{stickerId}:{})})),
    visibleBody:'The delivered messages are in the shared conversation context.'};
}

// No text, raw model/provider IDs, paths, external addresses, source IDs,
// or error messages are written. Local opt-in marker; bounded log, no upload.
const kinds=new Set(['planner','replyer','conversation-summary','compaction','memory-learning','memory-recall','expression-selection','sticker-selection','proactive','unknown']);
const finishKinds=new Set(['stop','tool-calls','max-tokens','error','aborted','completed','blocked','cancelled','unknown']);
const errorCodes=new Set(['CONTEXT_WINDOW_EXCEEDED','DROY_CONTEXT_PRESSURE','COMPANION_CONTEXT_WINDOW_EXCEEDED','COMPANION_MODEL_FAILED','MAX_TOKENS','ABORTED','TIMEOUT','EMPTY_RESPONSE','COMPANION_CONTEXT_COMPACTION_STALLED','COMPANION_CONTEXT_SOURCE_TOO_LARGE','COMPANION_LEARNING_STALE']);
const numericFields=['turn','step','window','outputCap','estimatedInput','nativeEstimate','threshold','images','toolResults','toolCalls','snapshots','snapshotTokens','inputTokens','outputTokens','cacheReadTokens','cacheWriteTokens','totalTokens','before','after','pending','delivered','elapsedMs'];
const safeError=value=>errorCodes.has(value)?value:'unknown';
export function createContextTrace(home=process.env.DSH_HOME) {
  const directory=home?join(home,'logs'):null,marker=directory?join(directory,'context-trace.enabled'):null;
  const file=directory?join(directory,'context-trace.jsonl'):null,sessionIds=new Map(),routes=new Map();
  let serial=0;
  const enabled=()=>!!marker&&existsSync(marker);
  function alias(map,key) {
    if(key==null)return undefined;
    if(!map.has(key))map.set(key,randomUUID());
    return map.get(key);
  }
  function emit(event,session,fields={}) {
    if(!enabled())return;
    try {
      const entry={event,session:alias(sessionIds,session),time:Date.now()};
      if(kinds.has(fields.kind))entry.kind=fields.kind;
      if(finishKinds.has(fields.finish))entry.finish=fields.finish;
      if(fields.error!==undefined)entry.error=safeError(fields.error);
      if(typeof fields.request==='number')entry.request=fields.request;
      if(fields.route!==undefined)entry.route=alias(routes,fields.route);
      if(typeof fields.recovery==='boolean')entry.recovery=fields.recovery;
      if(typeof fields.hasUsage==='boolean')entry.hasUsage=fields.hasUsage;
      if(['reply','quiet','work','wait','none'].includes(fields.action))entry.action=fields.action;
      for(const key of numericFields)if(Number.isFinite(fields[key])&&fields[key]>=0)entry[key]=fields[key];
      mkdirSync(directory,{recursive:true,mode:0o700});
      if(existsSync(file)&&statSync(file).size>=512*1024)return;
      appendFileSync(file,JSON.stringify(entry)+'\n',{mode:0o600});
    }catch{/* Diagnostics cannot change runtime behavior. */}
  }
  async function* stream(kind,request,meta,next) {
    if(!enabled()){yield* next();return;}
    const requestId=++serial,started=Date.now(),session=request.sessionId;
    const shared={kind:kinds.has(kind)?kind:'unknown',request:requestId,route:JSON.stringify([request.provider,request.model]),...meta};
    emit('request-start',session,{...shared,...requestStats(request),outputCap:request.maxTokens});
    let usage,finish='unknown',error;
    try {
      for await(const chunk of next()) {
        if(chunk.type==='usage')usage=chunk.usage;
        if(chunk.type==='finish'){finish=chunk.reason?.kind;error=chunk.reason?.failure?.code;}
        yield chunk;
      }
    }catch(cause){error=cause?.code??'unknown';finish='error';throw cause;}
    finally {emit('request-end',session,{...shared,finish,error,...usage,hasUsage:!!usage,elapsedMs:Date.now()-started});}
  }
  return {enabled,emit,stream};
}
const failure=code=>({type:'finish',reason:{kind:'error',failure:{code,message:code}}});
const compactor=(ctx,agent)=>ctx.get('agentPresets')?.serviceFor(agent,'compaction')??agent.ctx.get('compaction');
const measurement=agent=>agent.ctx.get('tokenMeter')?.measure(agent.session);
const pressureCode='DROY_CONTEXT_PRESSURE';

// DSH pre-step runs before admitting the new user message and projected
// snapshot. Recheck the immutable, admitted request at the native stream
// seam. A local pressure outcome is settled by AgentLoop before its error
// hook runs native compaction; no already-built request is mutated.
export function installPlannerAdmission(ctx,getAgent,trace=createContextTrace()) {
  const steps=new WeakMap();
  const stop=ctx.on('llm/stream',async function*(request,next){
    const agent=getAgent(request.sessionId);
    const planner=agent&&isAgentLoopRequest(request),summary=agent&&request.purpose==='compaction';
    if(!planner&&!summary){yield* next();return;}
    const route=agent.session.requestContext?.(),window=route?.provider===request.provider&&route?.model===request.model
      ?route.contextWindow:undefined;
    const step=steps.get(agent),meter=planner?measurement(agent):undefined;
    const stats=requestStats(request),nativeEstimate=meter?.totalTokens;
    const cap=request.maxTokens,estimate=Math.max(stats.estimatedInput,nativeEstimate??0);
    const threshold=smallWindow(window)&&Number.isSafeInteger(cap)?pressureThreshold(window,cap):undefined;
    const meta={window,nativeEstimate,threshold,turn:step?.turn,step:step?.step};
    let rejected;
    if(!request.signal?.aborted&&smallWindow(window)) {
      if(planner&&step&&!step.pressure&&threshold>0&&nativeEstimate>=threshold&&compactor(ctx,agent)) {
        step.pressure=true;rejected=pressureCode;
      } else if(hardPressure(window,cap,estimate))rejected=CONTEXT_WINDOW_EXCEEDED_CODE;
    }
    yield* trace.stream(planner?'planner':'compaction',request,meta,async function*(){
      if(rejected){trace.emit('admission',request.sessionId,{...meta,error:rejected,estimatedInput:estimate,outputCap:cap});yield failure(rejected);return;}
      yield* next();
    });
  });
  function attach(agent) {
    agent.ctx.on('agent/pre-step',async(payload,next)=>{
      if(payload.agent===agent){
        steps.set(agent,{turn:payload.turn,step:payload.step,pressure:false,handled:false});
        retirePlannerSnapshots(agent.session,payload);
      }
      return next();
    },{prepend:true});
    agent.ctx.on('agent/request-error',async(payload,next)=>{
      const step=steps.get(agent);
      if(payload.agent===agent&&payload.failure?.code===pressureCode&&step?.pressure&&!step.handled&&!payload.signal?.aborted) {
        step.handled=true;
        const before=measurement(agent)?.totalTokens;
        let error;
        try {await compactor(ctx,agent)?.compactIfNeeded(agent,'pressure',payload.signal);}
        catch(cause){error=cause?.code??'unknown';}
        const after=measurement(agent)?.totalTokens;
        trace.emit('pressure-compaction',agent.id,{turn:step.turn,step:step.step,before,after,error});
        if(payload.signal?.aborted)return next();
        retirePlannerSnapshots(agent.session,payload);
        return {kind:'retry'};
      }
      const action=await next();
      if(payload.agent===agent&&action?.kind==='retry'&&!payload.signal?.aborted) {
        trace.emit('request-retry',agent.id,{turn:step?.turn,step:step?.step,error:payload.failure?.code,recovery:true});
        retirePlannerSnapshots(agent.session,payload);
      }
      return action;
    },{prepend:true});
  }
  return {attach,stop};
}
