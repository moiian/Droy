import { createSystemMessage } from '@deepseek-ai/dsh-llm';

// Only DSH-owned snapshots containing the companion's shared context are
// superseded. Keep the original log and use native single-node replacements;
// empty system nodes have no wire message in DSH 0.2.1-rc.5.
export function retirePlannerSnapshots(session,{turn,step,signal}) {
  signal?.throwIfAborted();
  const nodes=[...session.surface.nodes];
  for(const seq of nodes){
    const event=session.eventAt(seq);
    if(event?.type!=='user/message')continue;
    const source=event.data.source;
    if(source?.kind!=='runtime-context'||source.form!=='snapshot'||
      !source.sections?.some(section=>section.name==='droy:shared-conversation'))continue;
    // Never rewrite the protected surface head, even on malformed legacy data.
    if(seq===nodes[0])continue;
    session.append('system/message',{turn,step,message:createSystemMessage('')},
      {surfaceOp:{op:'replace',startSeq:seq,endSeq:seq},sourceEventSeqs:[seq]});
  }
}

// A manual retry re-enqueues the same durable companion message IDs in a
// new turn. Replace only exact previous failed, side-effect-free input
// envelopes when an identical fresh one is already claimed by AgentLoop.
// The event log, successful turns, tool pairs and real user chat stay intact.
function companionEnvelope(message) {
  if(message?.role!=='user'||message.source?.kind!=='user'||message.content?.[0]?.type!=='text')return;
  try{
    const body=JSON.parse(message.content[0].text);
    if(!Array.isArray(body.userMessages)||!body.userMessages.length||body.internalTaskResults!==undefined||
      !body.userMessages.every(item=>typeof item.id==='string'&&item.id.length))return;
    return JSON.stringify(message.content);
  }catch{return;}
}
export function retireFailedPlannerInputs(session,{turn,step,signal,messages=[]}) {
  signal?.throwIfAborted();
  if(step!==1)return 0;
  const claimed=new Set(messages.map(companionEnvelope).filter(Boolean));
  if(!claimed.size)return 0;
  let previous,retired=0;
  const nodes=new Set(session.surface.nodes),head=session.surface.nodes[0];
  for(const event of session.snapshotEvents()){
    if(event.type==='turn/start')previous={turn:event.data.turn,inputs:[],sideEffects:false};
    else if(previous&&event.type==='user/message') {
      if(nodes.has(event.seq)&&event.seq!==head&&claimed.has(companionEnvelope(event.data)))previous.inputs.push(event.seq);
    }else if(previous&&(event.type==='assistant/message'||event.type==='tool/result'))previous.sideEffects=true;
    else if(previous&&event.type==='turn/end'){
      if(previous.turn<turn&&event.data.reason?.kind==='error'&&!previous.sideEffects){
        for(const seq of previous.inputs){
          signal?.throwIfAborted();
          session.append('system/message',{turn,step,message:createSystemMessage('')},
            {surfaceOp:{op:'replace',startSeq:seq,endSeq:seq},sourceEventSeqs:[seq]});
          retired++;
        }
      }
      previous=undefined;
    }
  }
  return retired;
}
