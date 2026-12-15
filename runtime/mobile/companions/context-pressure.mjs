import { createHash } from 'node:crypto';
import { isAgentLoopRequest, CONTEXT_WINDOW_EXCEEDED_CODE } from '@deepseek-ai/dsh-llm';
import { toolPairingBalancedBefore, toolPairingBalancedAfter } from '@deepseek-ai/dsh-compaction';
import { retirePlannerSnapshots, retireFailedPlannerInputs } from './planner-snapshots.mjs';

import {createContextTrace,smallWindow,requestStats,hardPressure,pressureThreshold,summaryReasoningEffort,compactionErrorCode} from './context-budget.mjs';
export * from './context-budget.mjs';
const failure=code=>({type:'finish',reason:{kind:'error',failure:{code,message:code}}});
// The native backend lives in an isolated, retained preset generation. Do
// not confuse an agent's scoped service visibility with the host registry.
export function resolvePlannerCompactor(ctx,agent) {
  const registries=new Set([ctx.get('agentPresets'),agent.ctx.get('agentPresets'),ctx.root?.get?.('agentPresets')]);
  for(const registry of registries) {
    const engine=registry?.serviceFor?.(agent,'compaction');
    if(typeof engine?.compactIfNeeded==='function')return engine;
  }
  const engine=agent.ctx.get('compaction');
  return typeof engine?.compactIfNeeded==='function'?engine:undefined;
}
const measurement=agent=>agent.ctx.get('tokenMeter')?.measure(agent.session);

// Native overflow selection retains only the final surface node. After
// AgentLoop admits the fresh user message and its runtime snapshot, that
// final node can be the snapshot, not the user's question. Use the native
// region transaction, but restrict this post-admission recovery to a
// balanced historical prefix. Pre-step native automatic compaction remains
// installed; this helper is only for Droy's local, admitted-request recovery.
export function priorTurnCompactionRange(session,turn) {
  const boundary=session.snapshotEvents().findLast(e=>e.type==='turn/start'&&e.data.turn===turn)?.seq;
  if(boundary===undefined)return null;
  const nodes=session.surface.nodes;
  const start=session.eventAt(nodes[0])?.type==='system/message'?1:0;
  if(start>=nodes.length||!toolPairingBalancedBefore(session,nodes[start]))return null;
  let end=start-1;
  for(let index=start;index<nodes.length;index++){
    const seq=nodes[index],event=session.eventAt(seq);
    if(!event)return null;
    // Retiring an old snapshot creates a newer empty system node at its
    // original position. Such non-wire nodes do not end the historical span.
    if(seq>=boundary&&!(event.type==='system/message'&&session.deriveEventMessage(event)===null))break;
    if(toolPairingBalancedAfter(session,seq))end=index;
  }
  return end<start?null:{start:nodes[start],end:nodes[end]};
}

const pressureCode='DROY_CONTEXT_PRESSURE';
const imagePressureCode='DROY_IMAGE_PRESSURE';

// Reuse DSH's durable image-offload projection. Never remove original images
// or tool pairs. The current turn's user and tool images remain protected.
export function olderImageTargets(session,turn,keep,deficit=Infinity,pricing) {
  const older=[];
  const start=session.snapshotEvents().findLast(e=>e.type==='turn/start'&&e.data.turn===turn)?.seq??Infinity;
  for(const seq of session.surface.nodes) {
    const event=session.eventAt(seq);
    if(event?.type!=='user/message'&&event?.type!=='tool/result')continue;
    if(seq>=start||event.data.turn===turn)continue;
    const message=session.deriveEventMessage(event);
    let index=0;
    for(const block of message?.content??[])if(block.type==='image'){
      if(!block.offloaded)older.push({seq,index,block});
      index++;
    }
  }
  const selected=older.slice(0,Math.max(0,older.length-keep)),targets=new Map();
  const prices=pricing?.priceImages(selected.map(item=>item.block));
  for(const [i,{seq,index}] of selected.entries()){
    if(deficit<=0)break;
    if(!targets.has(seq))targets.set(seq,[]);
    targets.get(seq).push(index);
    deficit-=Math.max(1,(prices?.[i]?.visualTokens??2048)-32);
  }
  return [...targets].map(([seq,imageIndexes])=>({seq,imageIndexes}));
}

// Identical immutable attachment content can appear in both the user input
// and companion_attachment tool result. Keep its latest live occurrence,
// replace only redundant pixels with the native offload projection. Text,
// tool pairs and all durable source refs remain available for re-reading.
export function duplicateImageTargets(session) {
  const seen=new Set(),targets=[];
  for(const seq of [...session.surface.nodes].reverse()){
    const event=session.eventAt(seq);
    if(event?.type!=='user/message'&&event?.type!=='tool/result')continue;
    const images=(session.deriveEventMessage(event)?.content??[]).filter(block=>block.type==='image');
    const indexes=[];
    for(let index=images.length-1;index>=0;index--){
      const image=images[index],key=image.attachment?.attachmentId;
      if(image.offloaded===true||typeof key!=='string'||!key)continue;
      if(seen.has(key))indexes.unshift(index);else seen.add(key);
    }
    if(indexes.length)targets.unshift({seq,imageIndexes:indexes});
  }
  return targets;
}
function mergeImageTargets(...groups){
  const result=new Map();
  for(const group of groups)for(const {seq,imageIndexes} of group){
    if(!result.has(seq))result.set(seq,new Set());
    for(const index of imageIndexes)result.get(seq).add(index);
  }
  return [...result].map(([seq,indexes])=>({seq,imageIndexes:[...indexes].sort((a,b)=>a-b)}));
}

// DSH pre-step runs before admitting the new user message and projected
// snapshot. Recheck the immutable, admitted request at the native stream
// seam. A local pressure outcome is settled by AgentLoop before its error
// hook runs native compaction; no already-built request is mutated.
export function installPlannerAdmission(ctx,getAgent,trace=createContextTrace()) {
  const steps=new WeakMap(),refreshers=new WeakMap(),stalled=new WeakMap();
  const managedAgents=new WeakSet(),softAutoAgents=new WeakSet(),guardedEngines=new WeakSet(),nativeNoGain=new WeakMap();
  const skipNativeNoGain=Symbol('droy-native-no-gain-skip');
  const nativeRegionKey=(agent,start,end)=>{
    const route=agent.session.requestContext?.(),nodes=agent.session.surface.nodes;
    const sIdx=nodes.indexOf(start),eIdx=nodes.indexOf(end);
    const slice=sIdx>=0&&eIdx>=sIdx?nodes.slice(sIdx,eIdx+1):[start,end];
    const active=slice.flatMap(seq=>{
      const ev=agent.session.eventAt(seq),msg=ev?agent.session.deriveEventMessage(ev):null;
      if(!msg)return [];
      const offloaded=(msg.content??[]).filter(b=>b.type==='image'&&b.offloaded).length;
      return [[seq,offloaded]];
    });
    return createHash('sha256').update(JSON.stringify([
      route?.provider,route?.model,route?.contextWindow,agent.options?.maxTokens,active,
    ])).digest('hex');
  };
  const nativeRouteKey=agent=>{
    const route=agent.session.requestContext?.();
    return JSON.stringify([route?.provider,route?.model,route?.contextWindow,agent.options?.maxTokens]);
  };
  const rangeTokens=(agent,range)=>{
    if(!range)return 0;
    const nodes=measurement(agent)?.nodes??[],first=nodes.findIndex(n=>n.seq===range.start),last=nodes.findIndex(n=>n.seq===range.end);
    return first<0||last<first?0:nodes.slice(first,last+1).reduce((n,item)=>n+item.tokens,0);
  };
  const isNativeNoGain=(agent,range,allowGrowth=false)=>{
    if(!range)return false;
    const state=nativeNoGain.get(agent),now=Date.now();
    if(!state)return false;
    const key=nativeRegionKey(agent,range.start,range.end),until=state.regions.get(key);
    if(until&&now<until)return true;
    if(until)state.regions.delete(key);
    if(allowGrowth&&state.route===nativeRouteKey(agent)&&now<state.until&&rangeTokens(agent,range)<state.tokens+512)return true;
    return false;
  };
  const rememberNativeNoGain=(agent,range,key)=>{
    const now=Date.now();
    let state=nativeNoGain.get(agent);
    if(!state){state={regions:new Map(),route:'',tokens:0,until:0};nativeNoGain.set(agent,state);}
    for(const [k,until] of state.regions)if(until<=now)state.regions.delete(k);
    if(state.regions.size>=8)state.regions.delete(state.regions.keys().next().value);
    state.regions.set(key,now+60000);
    state.route=nativeRouteKey(agent);
    state.tokens=rangeTokens(agent,range);
    state.until=now+60000;
  };
  const position=(agent,turn,step)=>{
    let current=steps.get(agent);
    if(!current||current.turn!==turn||current.step!==step){
      current={turn,step,attempts:0,imageHandled:false,localHard:false};
      steps.set(agent,current);
    }
    return current;
  };
  const currentStep=agent=>{
    // A step/start is committed before dispatch, even if a pre-step listener
    // was missed. Use the durable position as a fallback, not a new retry
    // counter on every attempted request.
    const current=steps.get(agent);
    if(current)return current;
    const event=agent.session.snapshotEvents().findLast(e=>e.type==='step/start'||e.type==='step/end'||e.type==='turn/end');
    if(event?.type==='step/start')return position(agent,event.data.turn,event.data.step);
  };
  const stop=ctx.on('llm/stream',async function*(request,next){
    const agent=getAgent(request.sessionId);
    const planner=agent&&isAgentLoopRequest(request),summary=agent&&request.purpose==='compaction';
    if(!planner&&!summary){yield* next();return;}
    // Pinned native summarizer uses a standalone mutable request. The LLM
    // seam resolves controls after the waterfall. Do not change a prepared
    // or frozen Planner request, and do not invent undeclared capabilities.
    if(summary&&Object.isExtensible(request)&&typeof ctx.llm.resolveModelInfo==='function'){
      try {
        const effort=summaryReasoningEffort(await ctx.llm.resolveModelInfo(request.provider,request.model,request.signal));
        if(effort)request.reasoningEffort=effort;
      } catch {request.signal?.throwIfAborted();}
    }
    const route=agent.session.requestContext?.(),window=route?.provider===request.provider&&route?.model===request.model
      ?route.contextWindow:undefined;
    const step=planner?currentStep(agent):steps.get(agent),meter=planner?measurement(agent):undefined;
    const pricing=ctx.llm.imageRequestPricing?.(request.provider,request.model);
    const stats=requestStats(request,pricing),nativeEstimate=meter?.totalTokens;
    const cap=request.maxTokens,estimate=Math.max(stats.estimatedInput,nativeEstimate??0);
    const threshold=smallWindow(window)&&Number.isSafeInteger(cap)?pressureThreshold(window,cap):undefined;
    const hard=hardPressure(window,cap,estimate),engine=planner?resolvePlannerCompactor(ctx,agent):undefined;
    const meta={...stats,window,nativeEstimate,threshold,turn:step?.turn,step:step?.step,
      ...(planner?{compactorAvailable:!!engine,autoEnabled:engine?.config?.auto,stepAvailable:!!step,
        pressureAttempts:step?.attempts,hard}: {})};
    let rejected,decision;
    if(!request.signal?.aborted&&smallWindow(window)) {
      if(planner&&step){
        step.localHard=false;
        if(!step.imageHandled&&stats.images>0) {
          const duplicate=stats.images>1?duplicateImageTargets(agent.session):[];
          const deficit=estimate-(hard?window-cap-256:threshold)+1;
          const older=!duplicate.length&&deficit>0?olderImageTargets(agent.session,step.turn,0,deficit,pricing):[];
          const targets=mergeImageTargets(duplicate,older);
          if(targets.length){step.imageTargets=targets;step.dedup=duplicate.length>0;rejected=imagePressureCode;}
        }
      }
      if(!rejected&&planner&&(hard||(threshold>0&&estimate>=threshold))) {
        const range=step&&engine?priorTurnCompactionRange(agent.session,step.turn):null;
        const nodes=meter?.nodes??[],first=range?nodes.findIndex(n=>n.seq===range.start):-1;
        const history=first<0?0:nodes.slice(first,nodes.findIndex(n=>n.seq===range.end)+1).reduce((n,item)=>n+item.tokens,0);
        const shared=refreshers.has(agent)?Math.max(0,stats.snapshotTokens-2048):0;
        const gap=Math.max(1,estimate-(hard?window-cap-256:threshold)+1);
        // Do not include the evolving assistant tail or turn number in the cooldown key;
        // model/budget, region, user inputs and shared snapshot still invalidate it.
        const key=createHash('sha256').update(JSON.stringify([request.provider,request.model,window,cap,
          range,history,request.messages.filter(m=>m.role==='user'||m.source?.kind==='runtime-context')
            .map(m=>m.content)])).digest('hex');
        const last=stalled.get(agent),nativeSuppressed=!hard&&isNativeNoGain(agent,range,true);
        if(!step)decision='no-step';
        else if(!hard&&last?.key===key&&Date.now()<last.until)decision='no-progress';
        else if(!hard&&(history<256||nativeSuppressed)&&shared<65)decision='no-progress';
        else if(step.attempts>=2||(!hard&&step.attempts>0))decision='retry-limit';
        else if(!hard&&engine?.config?.auto===false)decision='auto-disabled';
        else if(!engine&&!refreshers.has(agent))decision='no-compactor';
        else {
          // Local hard rejection must get its own recovery even if native
          // auto hooks are disabled, absent or already used for this step.
          // Soft recovery respects the preset's automatic setting.
          rejected=hard?CONTEXT_WINDOW_EXCEEDED_CODE:pressureCode;
          step.plan={code:rejected,hard,estimate,threshold,window,cap,snapshotTokens:stats.snapshotTokens,
            key,range,history,shared,gap};
          decision='recover';
        }
        if(hard&&step)step.localHard=true;
      }
      if(!rejected&&hard)rejected=CONTEXT_WINDOW_EXCEEDED_CODE;
    }
    yield* trace.stream(planner?'planner':'compaction',request,meta,async function*(){
      if(decision)trace.emit('pressure-decision',request.sessionId,{...meta,decision,estimatedInput:estimate,outputCap:cap});
      if(rejected){trace.emit('admission',request.sessionId,{...meta,error:rejected,estimatedInput:estimate,outputCap:cap});yield failure(rejected);return;}
      yield* next();
    });
  });
  function attach(agent,refreshShared) {
    managedAgents.add(agent);
    if(refreshShared)refreshers.set(agent,refreshShared);
    const compactor=resolvePlannerCompactor(ctx,agent);
    if(compactor&&!guardedEngines.has(compactor)&&typeof compactor.compactIfNeeded==='function'&&typeof compactor.compactRegion==='function') {
      guardedEngines.add(compactor);
      const origIfNeeded=compactor.compactIfNeeded.bind(compactor),origRegion=compactor.compactRegion.bind(compactor);
      compactor.compactIfNeeded=async function(targetAgent,trigger,signal){
        if(trigger!=='pressure'||!managedAgents.has(targetAgent))return origIfNeeded(targetAgent,trigger,signal);
        softAutoAgents.add(targetAgent);
        try {return await origIfNeeded(targetAgent,trigger,signal);}
        catch(error){if(error===skipNativeNoGain)return null;throw error;}
        finally{softAutoAgents.delete(targetAgent);}
      };
      compactor.compactRegion=async function(start,end,targetAgent,signal){
        if(!managedAgents.has(targetAgent))return origRegion(start,end,targetAgent,signal);
        const key=nativeRegionKey(targetAgent,start,end);
        if(softAutoAgents.has(targetAgent)&&isNativeNoGain(targetAgent,{start,end})) {
          trace.emit('pressure-decision',targetAgent.id,{decision:'no-progress',hard:false});
          throw skipNativeNoGain;
        }
        try {
          const result=await origRegion(start,end,targetAgent,signal);
          nativeNoGain.delete(targetAgent);
          return result;
        } catch(error) {
          const code=compactionErrorCode(error);
          if(code==='COMPACTION_NOT_SMALLER'||code==='COMPACTION_EMPTY_SUMMARY')rememberNativeNoGain(targetAgent,{start,end},key);
          throw error;
        }
      };
    }
    // A proposed step can be rejected or skipped. JSONL replay requires
    // every system/message replacement to be inside an actual open step.
    agent.ctx.on('agent/pre-step',async(payload,next)=>{
      if(payload.agent===agent)position(agent,payload.turn,payload.step).claimed=payload.messages;
      return next();
    },{prepend:true});
    agent.ctx.on('agent/request',async(payload,next)=>{
      const step=steps.get(agent);
      if(payload.agent===agent&&step?.claimed&&step.turn===payload.turn&&step.step===payload.step){
        const messages=step.claimed;
        delete step.claimed;
        const retiredInputs=retireFailedPlannerInputs(agent.session,{...payload,messages});
        if(retiredInputs)trace.emit('retry-input-dedup',agent.id,{turn:payload.turn,step:payload.step,retiredInputs});
        retirePlannerSnapshots(agent.session,payload);
      }
      return next();
    },{prepend:true});
    agent.ctx.on('agent/request-error',async(payload,next)=>{
      if(payload.agent!==agent)return next();
      const step=position(agent,payload.turn,payload.step);
      if(payload.signal?.aborted)return next();
      if(payload.failure?.code===imagePressureCode&&step.imageTargets&&!step.imageHandled) {
        step.imageHandled=!step.dedup||step.dedupDone;
        step.dedupDone=true;
        try{
          agent.session.append('image/offload',{targets:step.imageTargets});
          trace.emit('image-offload',agent.id,{turn:step.turn,step:step.step,offloadedImages:step.imageTargets.reduce((n,t)=>n+t.imageIndexes.length,0)});
          retirePlannerSnapshots(agent.session,payload);
          return {kind:'retry'};
        }catch{return next();}
      }
      if(step.plan&&payload.failure?.code===step.plan.code&&step.attempts<2) {
        const plan=step.plan;delete step.plan;step.attempts++;
        const engine=resolvePlannerCompactor(ctx,agent),before=measurement(agent)?.totalTokens;
        const generation=agent.session.surface.replaceGeneration;
        const progress=()=>agent.session.surface.replaceGeneration>generation;
        let error,sharedProgress=false,sharedError;
        const refresh=refreshers.get(agent);
        const tryShared=async gap=>{
          if(payload.signal?.aborted||!refresh||plan.shared<65)return;
          const maxContextTokens=Math.max(2048,plan.snapshotTokens-Math.max(256,gap+128));
          try{sharedProgress=await refresh({signal:payload.signal,maxContextTokens,hard:plan.hard});}
          catch(cause){sharedError=cause?.code??'unknown';}
        };
        const sharedFirst=plan.shared>=plan.gap&&plan.history<plan.gap+256;
        if(sharedFirst)await tryShared(plan.gap);
        const skipNative=!plan.hard&&isNativeNoGain(agent,plan.range,true);
        if(!sharedProgress&&!skipNative&&engine&&plan.range&&(plan.hard||plan.history>=256)&&!payload.signal?.aborted) {
          try {
            await engine.compactRegion(plan.range.start,plan.range.end,agent,payload.signal);
          }catch(cause){error=compactionErrorCode(cause);}
        }
        const after=measurement(agent)?.totalTokens,nativeProgress=progress();
        const remaining=plan.gap-Math.max(0,(before??0)-(after??0));
        if(!sharedFirst&&remaining>0)await tryShared(remaining);
        if(!nativeProgress&&!sharedProgress)stalled.set(agent,{key:plan.key,until:Date.now()+30000});
        else stalled.delete(agent);
        trace.emit('pressure-compaction',agent.id,{turn:step.turn,step:step.step,before,after,error,
          compactorAvailable:!!engine,autoEnabled:engine?.config?.auto,hard:plan.hard,
          pressureAttempts:step.attempts,nativeProgress,sharedProgress});
        if(sharedError)trace.emit('pressure-decision',agent.id,{turn:step.turn,step:step.step,decision:'shared-failed',error:sharedError});
        if(payload.signal?.aborted)return next();
        if(nativeProgress||sharedProgress||!plan.hard){
          retirePlannerSnapshots(agent.session,payload);
          trace.emit('request-retry',agent.id,{turn:step.turn,step:step.step,error:plan.code,recovery:true,pressureAttempts:step.attempts});
          return {kind:'retry'};
        }
        // No durable or shared-context progress: preserve the canonical
        // overflow and the original history, instead of retrying unchanged.
        trace.emit('pressure-decision',agent.id,{turn:step.turn,step:step.step,decision:'no-progress',hard:true});
        return undefined;
      }
      if(step.localHard&&payload.failure?.code===CONTEXT_WINDOW_EXCEEDED_CODE)return undefined;
      // Provider-reported overflow and unrelated failures keep their native
      // recovery path. Only local admission owns the above bounded attempts.
      const action=await next();
      if(action?.kind==='retry'&&!payload.signal?.aborted) {
        trace.emit('request-retry',agent.id,{turn:step.turn,step:step.step,error:payload.failure?.code,recovery:true});
        retirePlannerSnapshots(agent.session,payload);
      }
      return action;
    },{prepend:true});
  }
  return {attach,stop};
}
