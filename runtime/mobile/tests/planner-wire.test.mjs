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
const {Context}=await import('@deepseek-ai/cordis');
const {default:Llm,LlmAdapter,createUserMessage,ToolCallId}=await import('@deepseek-ai/dsh-llm');
const {default:SessionStore}=await import('@deepseek-ai/dsh-session');
const {default:Projection}=await import('@deepseek-ai/dsh-session-projection');
const {default:Prompt}=await import('@deepseek-ai/dsh-system-prompt');
const {default:Tools,defineTool}=await import('@deepseek-ai/dsh-tools');
const {default:AgentRegistry}=await import('@deepseek-ai/dsh-agent');
const {default:AgentLoop}=await import('@deepseek-ai/dsh-agent-loop');
const {default:TokenMeter}=await import('@deepseek-ai/dsh-token-meter');
const {default:Compaction}=await import('@deepseek-ai/dsh-compaction-basic');
const {retirePlannerSnapshots}=await import('../companions/planner-snapshots.mjs');

const {installPlannerAdmission,requestStats,smallWindowControls}=await import('../companions/context-pressure.mjs');
class FixtureAdapter extends LlmAdapter {
  constructor(window,tool=false){super();this.window=window;this.tool=tool;this.calls=[];this.summaries=[];}
  async resolveModel(provider,model){return {provider,id:model,name:model,context:{contextWindow:this.window},defaultMaxTokens:2048};}
  async *stream(options){
    const summary=options.purpose==='compaction'||options.messages.at(-1)?.content.some(b=>b.type==='text'&&b.text.includes('acting as a compaction engine'));
    if(summary)this.summaries.push(options);else this.calls.push(options);
    if(!summary&&this.tool&&this.calls.length===1){
      yield {type:'block-start',index:0,blockType:'tool-call'};
      yield {type:'block-end',index:0,block:{type:'tool-call',id:ToolCallId('fixture-tool-id'),name:'fixture_tool',arguments:'{}'}};
      yield {type:'finish',reason:{kind:'tool-calls'}};return;
    }
    const text=summary?'Synthetic checkpoint: preserve the blue bicycle.':'Synthetic reply.';
    yield {type:'block-start',index:0,blockType:'text'};
    yield {type:'block-end',index:0,block:{type:'text',text}};
    yield {type:'finish',reason:{kind:'stop'}};
  }
}
async function fixture(t,{window=16384,auto=false,tool=false,admission=false}={}){
  const ctx=new Context();
  t.after(()=>ctx.fiber.dispose());
  await ctx.plugin(Llm);
  await ctx.plugin(SessionStore);
  await ctx.plugin(Projection);
  await ctx.plugin(Prompt,{includeHarnessIdentity:false,includeRuntimeContext:true});
  await ctx.plugin(Tools,{mode:'native'});
  await ctx.plugin(AgentRegistry);
  const adapter=new FixtureAdapter(window,tool);ctx.llm.registerAdapter(['fixture'],adapter);
  if(tool)ctx.tools.register(defineTool({name:'fixture_tool',description:'Synthetic action.',parameters:{},output:{schema:{type:'json'},render:(_args,result)=>[{type:'text',text:JSON.stringify(result)}]},async execute(){return {ok:true};}}));
  await ctx.plugin(TokenMeter);
  await ctx.plugin(Compaction,{auto,headroomTokens:4096,maxTokens:1024});
  await ctx.plugin(AgentLoop,{agents:[]});
  const agent=await ctx.agentLoop.create('fixture-loop-'+window,{provider:'fixture',model:'fixture',maxTokens:2048},{});
  let messages=1;
  const preStepPressure=[];
  let snapshotText='';
  agent.ctx.on('system-prompt/assemble',async (_assembly,_context,next)=>{
    const assembly=await next();
    assembly.contexts.push({name:'droy:shared-conversation',text:JSON.stringify({messages,...(snapshotText?{snapshotText}:{})}),interpolate:false});
    return assembly;
  },{prepend:true});
  if(admission)installPlannerAdmission(ctx,id=>id===agent.id?agent:undefined).attach(agent);
  else agent.ctx.on('agent/pre-step',async(payload,next)=>{
    if(payload.agent===agent){retirePlannerSnapshots(agent.session,payload);preStepPressure.push(ctx.tokenMeter.measure(agent.session).totalTokens);}return next();
  },{prepend:true});
  async function send(text,n,snapshot='',expected='completed'){
    messages=n;snapshotText=snapshot;
    agent.followup(createUserMessage({content:[{type:'text',text}],source:{kind:'user'}}));
    await agent.whenIdle();
    assert.equal(agent.session.snapshotEvents().findLast(e=>e.type==='turn/end')?.data.reason.kind,expected);
  }
  return {agent,adapter,send,meter:ctx.tokenMeter,preStepPressure};
}
const snapshots=messages=>messages.filter(m=>m.source?.kind==='runtime-context'&&m.source.sections?.some(s=>s.name==='droy:shared-conversation'));
test('real AgentLoop re-admits one current snapshot, preserving the real tool pair',async t=>{
  const {adapter,send}=await fixture(t,{tool:true});
  for(const n of [1,1,2,3,4])await send('fixture user '+n,n);
  assert.equal(adapter.calls.length,6);
  for(const call of adapter.calls)assert.equal(snapshots(call.messages).length,1);
  const last=adapter.calls.at(-1);
  assert.ok(last.messages.some(m=>m.role==='assistant'&&m.content.some(b=>b.type==='tool-call')));
  assert.ok(last.messages.some(m=>m.role==='tool'&&m.content.length));
  assert.equal(last.maxTokens,2048);
  assert.equal(snapshots(last.messages)[0].source.sections.find(s=>s.name==='droy:shared-conversation').text,JSON.stringify({messages:4}));
});
for(const window of [16384,32768])test('real DSH compaction call uses 1024 output cap at '+window,async t=>{
  const {agent,adapter,send,meter}=await fixture(t,{window,auto:true});
  const chunk='Fictional evidence blue bicycle, synthetic context. '.repeat(160);
  // Several individually retainable messages ensure there is a balanced old
  // span to compact instead of a single enormous message occupying the tail.
  for(let n=1;n<=30&&adapter.summaries.length===0;n++){
    await send('Turn '+n+' '+chunk,n);
    console.log('fixture pressure',window,n,meter.measure(agent.session).totalTokens);
  }
  await send('Continue after checkpoint.',31);
  assert.ok(adapter.summaries.length>0,'native pressure compaction must execute');
  for(const call of adapter.summaries)assert.equal(call.maxTokens,1024);
  const last=adapter.calls.at(-1);
  assert.equal(last.maxTokens,2048);
  assert.equal(snapshots(last.messages).length,1);
  assert.ok(last.messages.some(m=>m.content.some(b=>b.type==='text'&&b.text.includes('blue bicycle'))));
});

test('baseline reproduction: fresh large snapshot is absent from native pre-step pressure',async t=>{
  const {adapter,send,preStepPressure,meter,agent}=await fixture(t,{window:12288,auto:true});
  await send('A short synthetic fact.',1);
  await send('A short follow-up.',2,'long synthetic reply text '.repeat(2300));
  const request=adapter.calls.at(-1);
  const priced=request.messages.reduce((n,m)=>n+meter.estimateMessage(m),0);
  assert.ok(preStepPressure.at(-1)<6144);
  assert.ok(priced+request.maxTokens>12288);
  assert.equal(adapter.summaries.length,0);
  console.log('admission-gap fixture',{preStep:preStepPressure.at(-1),requestEstimate:priced,output:request.maxTokens});
});

test('admitted giant snapshot is rejected before provider dispatch',async t=>{
  const {adapter,send}=await fixture(t,{window:12288,auto:true,admission:true});
  await send('A short synthetic fact.',1);
  const calls=adapter.calls.length;
  await send('Follow-up.',2,'long synthetic reply text '.repeat(2300),'error');
  assert.equal(adapter.calls.length,calls);
});
test('explicit long output is preserved, CJK and visual estimates are nonzero',()=>{
  assert.equal(smallWindowControls({}, {context:{contextWindow:32768},defaultMaxTokens:4096}).maxTokens,4096);
  const stats=requestStats({messages:[{role:'user',content:[{type:'text',text:'汉'.repeat(1500)},{type:'image',attachment:{}}]}]});
  assert.equal(stats.images,1);assert.ok(stats.estimatedInput>=3548);
});

test('Replyer image selection protects current and explicitly targeted images',async()=>{
  const {replyImageIds}=await import('../companions/context-budget.mjs');
  const msgs=Array.from({length:6},(_,i)=>({id:'m'+i,role:'user',attachments:[{id:'i'+i,mediaType:'image/png'}]}));
  const selected=replyImageIds(msgs,{window:16384,cap:2048,targetId:'m0',inFlightIds:['m4','m5']});
  assert.deepEqual([...selected],['i0','i4','i5']);
  assert.equal(msgs[0].attachments[0].id,'i0');
});
