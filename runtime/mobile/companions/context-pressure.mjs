import { isAgentLoopRequest, CONTEXT_WINDOW_EXCEEDED_CODE } from '@deepseek-ai/dsh-llm';
import { retirePlannerSnapshots } from './planner-snapshots.mjs';

import {createContextTrace,smallWindow,requestStats,hardPressure,pressureThreshold} from './context-budget.mjs';
export * from './context-budget.mjs';
const failure=code=>({type:'finish',reason:{kind:'error',failure:{code,message:code}}});
const compactor=(ctx,agent)=>ctx.get('agentPresets')?.serviceFor?.(agent,'compaction')??agent.ctx.get('compaction');
const measurement=agent=>agent.ctx.get('tokenMeter')?.measure(agent.session);
const pressureCode='DROY_CONTEXT_PRESSURE';
const imagePressureCode='DROY_IMAGE_PRESSURE';

// Reuse DSH's durable image-offload projection. Never remove original images
// or tool pairs. The current turn's user and tool images remain protected.
export function olderImageTargets(session,turn,keep) {
  const older=[];
  const start=session.snapshotEvents().findLast(e=>e.type==='turn/start'&&e.data.turn===turn)?.seq??Infinity;
  for(const seq of session.surface.nodes) {
    const event=session.eventAt(seq);
    if(event?.type!=='user/message'&&event?.type!=='tool/result')continue;
    if(seq>=start||event.data.turn===turn)continue;
    const message=session.deriveEventMessage(event);
    let index=0;
    for(const block of message?.content??[])if(block.type==='image'){
      if(!block.offloaded)older.push({seq,index});
      index++;
    }
  }
  const selected=older.slice(0,Math.max(0,older.length-keep)),targets=new Map();
  for(const {seq,index} of selected){if(!targets.has(seq))targets.set(seq,[]);targets.get(seq).push(index);}
  return [...targets].map(([seq,imageIndexes])=>({seq,imageIndexes}));
}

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
    const stats=requestStats(request,ctx.llm.imageRequestPricing?.(request.provider,request.model)),nativeEstimate=meter?.totalTokens;
    const cap=request.maxTokens,estimate=Math.max(stats.estimatedInput,nativeEstimate??0);
    const threshold=smallWindow(window)&&Number.isSafeInteger(cap)?pressureThreshold(window,cap):undefined;
    const meta={...stats,window,nativeEstimate,threshold,turn:step?.turn,step:step?.step};
    let rejected;
    if(!request.signal?.aborted&&smallWindow(window)) {
      if(planner&&step&&!step.imageHandled&&stats.images>0&&estimate+cap+4096>window) {
        const targets=olderImageTargets(agent.session,step.turn,0);
        if(targets.length){step.imageTargets=targets;rejected=imagePressureCode;}
      }
      if(!rejected&&planner&&step&&!step.pressure&&threshold>0&&estimate>=threshold&&compactor(ctx,agent)?.config?.auto!==false&&compactor(ctx,agent)) {
        step.pressure=true;rejected=pressureCode;
      } else if(!rejected&&hardPressure(window,cap,estimate))rejected=CONTEXT_WINDOW_EXCEEDED_CODE;
    }
    yield* trace.stream(planner?'planner':'compaction',request,meta,async function*(){
      if(rejected){trace.emit('admission',request.sessionId,{...meta,error:rejected,estimatedInput:estimate,outputCap:cap});yield failure(rejected);return;}
      yield* next();
    });
  });
  function attach(agent) {
    agent.ctx.on('agent/pre-step',async(payload,next)=>{
      if(payload.agent===agent){
        steps.set(agent,{turn:payload.turn,step:payload.step,pressure:false,handled:false,imageHandled:false});
        retirePlannerSnapshots(agent.session,payload);
      }
      return next();
    },{prepend:true});
    agent.ctx.on('agent/request-error',async(payload,next)=>{
      const step=steps.get(agent);
      if(payload.agent===agent&&payload.failure?.code===imagePressureCode&&step?.imageTargets&&!step.imageHandled&&!payload.signal?.aborted) {
        step.imageHandled=true;
        try{
          agent.session.append('image/offload',{targets:step.imageTargets});
          trace.emit('image-offload',agent.id,{turn:step.turn,step:step.step,offloadedImages:step.imageTargets.reduce((n,t)=>n+t.imageIndexes.length,0)});
          retirePlannerSnapshots(agent.session,payload);
          return {kind:'retry'};
        }catch{return next();}
      }
      if(payload.agent===agent&&payload.failure?.code===pressureCode&&step?.pressure&&!step.handled&&!payload.signal?.aborted) {
        step.handled=true;
        const before=measurement(agent)?.totalTokens;
        let error;
        try {await compactor(ctx,agent)?.compactIfNeeded(agent,before>=pressureThreshold(agent.session.requestContext().contextWindow,agent.session.requestHeader().config.maxTokens)?'pressure':'context-overflow',payload.signal);}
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
