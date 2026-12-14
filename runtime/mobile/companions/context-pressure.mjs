import { isAgentLoopRequest, CONTEXT_WINDOW_EXCEEDED_CODE } from '@deepseek-ai/dsh-llm';
import { retirePlannerSnapshots } from './planner-snapshots.mjs';

import {createContextTrace,smallWindow,requestStats,hardPressure,pressureThreshold} from './context-budget.mjs';
export * from './context-budget.mjs';
const failure=code=>({type:'finish',reason:{kind:'error',failure:{code,message:code}}});
const compactor=(ctx,agent)=>ctx.get('agentPresets')?.serviceFor?.(agent,'compaction')??agent.ctx.get('compaction');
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
      if(planner&&step&&!step.pressure&&threshold>0&&nativeEstimate>=threshold&&compactor(ctx,agent)?.config?.auto!==false&&compactor(ctx,agent)) {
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
