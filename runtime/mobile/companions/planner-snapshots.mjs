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
