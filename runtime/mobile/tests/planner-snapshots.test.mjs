import test,{after} from 'node:test';
import assert from 'node:assert/strict';
import { createRequire,registerHooks } from 'node:module';
import { pathToFileURL } from 'node:url';
const installed=createRequire(new URL('../../dsh/package.json',import.meta.url));
const hook=registerHooks({resolve(specifier,context,next){
  if(specifier.startsWith('@deepseek-ai/'))return {url:pathToFileURL(installed.resolve(specifier)).href,shortCircuit:true};
  return next(specifier,context);
}});
after(()=>hook.deregister());
const {Session}=await import('@deepseek-ai/dsh-session');
const {createSystemMessage,createUserMessage}=await import('@deepseek-ai/dsh-llm');
const {retirePlannerSnapshots}=await import('../companions/planner-snapshots.mjs');
const append={surfaceOp:'append'};
const pos={turn:1,step:1};
function snapshot(session,n,name='droy:shared-conversation'){
  const sections=[{name,text:JSON.stringify({messages:Array.from({length:n},(_,i)=>'fixture-'+i)})}];
  return session.append('user/message',createUserMessage({
    content:[{type:'text',text:sections[0].text}],
    source:{kind:'runtime-context',form:'snapshot',sections}
  }),append);
}
const shared=messages=>messages.filter(m=>m.source?.kind==='runtime-context'&&m.source.sections?.some(s=>s.name==='droy:shared-conversation'));
test('supersede changing snapshots in the native session surface, not its durable log',()=>{
  const session=Session.create('fixture-session');
  session.append('system/message',{...pos,message:createSystemMessage('fixture-persona')},append);
  const user=session.append('user/message',createUserMessage({content:[{type:'text',text:'fixture-user'}],source:{kind:'user'}}),append);
  snapshot(session,1,'fixture-other-context');
  const legacy=[snapshot(session,1),snapshot(session,2)];
  const other=Session.create('fixture-other');
  other.append('system/message',{...pos,message:createSystemMessage('fixture-persona')},append);
  snapshot(other,1);
  for(const n of [1,1,2,3,4]){
    retirePlannerSnapshots(session,pos);
    const latest=snapshot(session,n);
    const messages=session.deriveMessages();
    assert.equal(shared(messages).length,1);
    assert.deepEqual(shared(messages)[0],latest.data);
    assert.ok(messages.some(m=>m.content?.some(c=>c.text==='fixture-user')));
    assert.ok(messages.some(m=>m.source?.sections?.some(s=>s.name==='fixture-other-context')));
    assert.equal(shared(other.deriveMessages()).length,1);
  }
  for(const e of [...legacy,user])assert.deepEqual(session.eventAt(e.seq),e);
  const restored=Session.create('fixture-session',Array.from({length:session.seq},(_,i)=>session.eventAt(i)));
  assert.equal(shared(restored.deriveMessages()).length,1);
  retirePlannerSnapshots(restored,pos);
  snapshot(restored,5);
  assert.equal(shared(restored.deriveMessages()).length,1);
});
test('cancellation leaves native history intact',()=>{
  const session=Session.create('fixture-cancel');
  session.append('system/message',{...pos,message:createSystemMessage('fixture-persona')},append);
  snapshot(session,1);
  const controller=new AbortController();controller.abort();
  assert.throws(()=>retirePlannerSnapshots(session,{...pos,signal:controller.signal}));
  assert.equal(shared(session.deriveMessages()).length,1);
});
