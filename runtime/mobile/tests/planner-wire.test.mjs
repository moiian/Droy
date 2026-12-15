import test,{after} from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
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
const imageOffload=await import('@deepseek-ai/dsh-compaction-image-offload');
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
async function fixture(t,{window=16384,auto=false,tool=false,admission=false,visual=false,maxTokens=2048,refreshSnapshot=false,noGain,trace}={}){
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
  if(visual)await ctx.plugin(imageOffload);
  await ctx.plugin(AgentLoop,{agents:[]});
  const agent=await ctx.agentLoop.create('fixture-loop-'+window,{provider:'fixture',model:'fixture',maxTokens},{});
  let messages=1;
  const preStepPressure=[];
  let snapshotText='';
  agent.ctx.on('system-prompt/assemble',async (_assembly,_context,next)=>{
    const assembly=await next();
    assembly.contexts=assembly.contexts.filter(x=>x.name!=='droy:shared-conversation');
    assembly.contexts.push({name:'droy:shared-conversation',text:JSON.stringify({messages,...(snapshotText?{snapshotText}:{})}),interpolate:false});
    return assembly;
  },{prepend:true});
  if(refreshSnapshot)agent.ctx.systemPrompt.context({name:'droy:shared-conversation',order:1000,interpolate:false,text:()=>JSON.stringify({messages,...(snapshotText?{snapshotText}:{})})});
  if(admission)installPlannerAdmission(ctx,id=>id===agent.id?agent:undefined,trace).attach(agent,noGain??(refreshSnapshot?async()=>{snapshotText='Synthetic recovered shared history: blue bicycle.';return true;}:undefined));
  else agent.ctx.on('agent/pre-step',async(payload,next)=>{
    if(payload.agent===agent){retirePlannerSnapshots(agent.session,payload);preStepPressure.push(ctx.tokenMeter.measure(agent.session).totalTokens);}return next();
  },{prepend:true});
  async function send(text,n,snapshot='',expected='completed',images=[]){
    messages=n;snapshotText=snapshot;
    agent.followup(createUserMessage({content:[{type:'text',text},...images],source:{kind:'user'}}));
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

const testImage=name=>({type:'image',attachment:{attachmentId:'sha256:'+createHash('sha256').update(name).digest('hex'),name,mediaType:'image/png',bytes:1,width:1,height:1}});
test('real AgentLoop offloads old image occurrences under pressure and protects the new image',async t=>{
  const {adapter,agent,send}=await fixture(t,{window:16384,auto:true,admission:true,visual:true});
  await send('First synthetic image.',1,'','completed',[testImage('old-a'),testImage('old-b')]);
  await send('Next synthetic image.',2,'','completed',[testImage('old-c'),testImage('old-d')]);
  await send('Compare a new synthetic image.',3,'','completed',[testImage('current'),testImage('current-b')]);
  const events=agent.session.snapshotEvents();
  assert.ok(events.some(e=>e.type==='image/offload'));
  const last=adapter.calls.at(-1);
  const native=last.messages.flatMap(m=>m.content).filter(b=>b.type==='image'&&!b.offloaded);
  assert.ok(native.some(b=>b.attachment.name==='current'));
  assert.ok(events.some(e=>e.type==='user/message'&&e.data.content.some(b=>b.type==='image'&&b.attachment.name==='old-a'&&!b.offloaded)));
});
test('provider-declared image pricing supersedes fallback',()=>{
  const stats=requestStats({messages:[{role:'user',content:[testImage('test')]}]}, {priceImages:()=>[{visualTokens:321,text:'visual placeholder'}]});
  assert.equal(stats.visualTokens,321);
});

test('local context trace is opt-in and emits only fixed diagnostic fields',async t=>{
  const {mkdtemp,mkdir,writeFile,readFile,rm}=await import('node:fs/promises');
  const {tmpdir}=await import('node:os');
  const {join}=await import('node:path');
  const {createContextTrace}=await import('../companions/context-budget.mjs');
  const home=await mkdtemp(join(tmpdir(),'droy-context-trace-'));
  t.after(()=>rm(home,{recursive:true,force:true}));
  const trace=createContextTrace(home);
  assert.equal(trace.enabled(),false);
  await mkdir(join(home,'logs'));
  await writeFile(join(home,'logs','context-trace.enabled'),'');
  const request={provider:'SECRET_PROVIDER',model:'SECRET_MODEL',sessionId:'SECRET_SESSION',maxTokens:2048,system:'SECRET_SYSTEM',messages:[{role:'user',content:[{type:'text',text:'SECRET_CHAT'}]}]};
  for await(const _ of trace.stream('replyer',request,{window:16384},async function*(){yield {type:'usage',usage:{inputTokens:123,outputTokens:45,unexpected:'SECRET_USAGE'}};yield {type:'finish',reason:{kind:'error',failure:{code:'SECRET_CODE',message:'SECRET_ERROR'}}};})){}
  const raw=await readFile(join(home,'logs','context-trace.jsonl'),'utf8');
  assert.ok(!raw.includes('SECRET_'));
  const [start,end]=raw.trim().split('\n').map(JSON.parse);
  assert.equal(start.outputCap,2048);assert.equal(end.inputTokens,123);assert.equal(end.error,'unknown');
  assert.equal(start.session,end.session);assert.equal(start.request,end.request);
});

test('admitted long Chinese turns compact and continue with a new native image',async t=>{
  const {adapter,send}=await fixture(t,{window:16384,auto:true,admission:true,visual:true});
  for(let i=1;i<=10;i++)await send('合成历史蓝色自行车。'.repeat(150),i);
  assert.ok(adapter.summaries.length>0);
  await send('Synthetic current image question.',11,'','completed',[testImage('after-long-chat')]);
  assert.ok(adapter.calls.at(-1).messages.some(m=>m.content.some(b=>b.type==='image'&&b.attachment.name==='after-long-chat'&&!b.offloaded)));
  for(const call of adapter.calls)assert.ok(requestStats(call).estimatedInput+call.maxTokens+256<=16384);
});
test('32K Planner actually dispatches configured 4096 output',async t=>{
  const {adapter,send}=await fixture(t,{window:32768,auto:true,admission:true,maxTokens:4096});
  await send('Synthetic long-form request.',1);
  assert.equal(adapter.calls.at(-1).maxTokens,4096);
});

test('hard admission recovers with native auto disabled, re-admits a registered refreshed snapshot and retains original history',async t=>{
  const events=[];
  const trace={emit:(event,_session,fields)=>events.push({event,...fields}),async *stream(_kind,_request,_meta,next){yield* next();}};
  const {agent,adapter,send}=await fixture(t,{window:16384,auto:false,admission:true,refreshSnapshot:true,trace,tool:true});
  for(let n=1;n<=8;n++)await send('Synthetic earlier turn '+n+' '+'保留蓝色自行车。'.repeat(90),n);
  await send('Current fictional question must survive.',9,'过去的合成历史。'.repeat(1250));
  const hard=events.find(e=>e.event==='admission'&&e.error==='CONTEXT_WINDOW_EXCEEDED');
  assert.ok(hard,'hard local rejection must be observed, not just a provider error');
  assert.equal(hard.window,16384);assert.equal(hard.outputCap,2048);
  assert.equal(hard.autoEnabled,false);assert.equal(hard.compactorAvailable,true);
  assert.ok(events.some(e=>e.event==='pressure-compaction'&&(e.nativeProgress||e.sharedProgress)));
  assert.ok(events.some(e=>e.event==='request-retry'&&e.error==='CONTEXT_WINDOW_EXCEEDED'));
  const last=adapter.calls.at(-1);
  assert.equal(snapshots(last.messages).length,1);
  assert.match(JSON.stringify(snapshots(last.messages)),/Synthetic recovered shared history/);
  assert.ok(last.messages.some(m=>m.content.some(b=>b.type==='text'&&b.text.includes('Current fictional question must survive.'))));
  assert.ok(requestStats(last).estimatedInput+last.maxTokens+256<=16384);
  assert.ok(agent.session.snapshotEvents().some(e=>e.type==='user/message'&&e.data.content.some(b=>b.type==='text'&&b.text.includes('Synthetic earlier turn 1'))));
  assert.ok(agent.session.snapshotEvents().some(e=>e.type==='tool/result'),'durable tool results survive');
});

test('manual retry of the same failed companion input does not accumulate live envelopes across turns',async t=>{
  const events=[];
  const trace={emit:(event,_session,fields)=>events.push({event,...fields}),async *stream(_kind,_request,_meta,next){yield* next();}};
  const {agent,adapter,send}=await fixture(t,{window:16384,auto:false,admission:true,trace});
  const input=JSON.stringify({userMessages:[{id:'retry-fixture-id',text:'The same unanswered fictional question.',type:'text'}]});
  const oversized='不可拟合的合成上下文。'.repeat(2200);
  const liveCopies=()=>agent.session.deriveMessages().filter(m=>m.source?.kind==='user'&&m.content[0]?.text===input).length;
  for(let n=1;n<=4;n++){
    await send(input,n,oversized,'error');
    assert.equal(liveCopies(),1,'exactly one live copy after each failed manual retry');
    assert.equal(adapter.calls.length,0);
  }
  assert.equal(events.filter(e=>e.event==='retry-input-dedup').length,3);
  await send(input,5,'Synthetic now-fit shared history.');
  assert.equal(liveCopies(),1);
  assert.equal(adapter.calls.length,1);
  assert.equal(snapshots(adapter.calls[0].messages).length,1);
  assert.equal(agent.session.snapshotEvents().filter(e=>e.type==='user/message'&&e.data.content[0]?.text===input).length,5,'all original attempts remain in durable log');
  assert.equal(agent.session.snapshotEvents().filter(e=>e.type==='turn/start').length,5,'same Planner session, no reset');
});

test('real Planner offloads only redundant image occurrences, retaining the current pixels and original log',async t=>{
  const {adapter,agent,send}=await fixture(t,{window:16384,auto:true,admission:true,visual:true});
  const image=testImage('duplicate-attachment'),different=testImage('distinct-attachment');
  await send('Fictional image input',1,'','completed',[image]);
  await send('Read that same image again and compare a second one',2,'','completed',[image,different]);
  const last=adapter.calls.at(-1);
  const live=last.messages.flatMap(m=>m.content).filter(b=>b.type==='image'&&!b.offloaded);
  assert.equal(live.filter(b=>b.attachment.attachmentId===image.attachment.attachmentId).length,1);
  assert.equal(live.filter(b=>b.attachment.attachmentId===different.attachment.attachmentId).length,1);
  const original=agent.session.snapshotEvents().filter(e=>e.type==='user/message').flatMap(e=>e.data.content);
  assert.equal(original.filter(b=>b.type==='image'&&b.attachment.attachmentId===image.attachment.attachmentId&&!b.offloaded).length,2);
  assert.ok(agent.session.snapshotEvents().some(e=>e.type==='image/offload'));
});

test('A3B geometry, limits, missing dimensions, per-route budgets and offload',async()=>{
  const {basaltTokens,imagePolicy,basaltPricing}=await import('../vision-budget.mjs');
  for(const [w,h,n] of [[3072,2048,6144],[1536,1024,1536],[1024,683,672], // JPEG Q88, Q55 and PNG share geometry.
    [1024,1024,1024],[320,2400,750],[336,320,100],[368,320,120],[1,1,64],[8192,8192,16384],[1,10000000,16384],[undefined,1,16384]])
    assert.equal(basaltTokens(w,h),n);
  const profile={droyVision:new Map([['a','basalt-daily'],['b','basalt-detail']]),requestImagePixelBudget:4194304,requestImageMaxBytes:1048576};
  assert.deepEqual(['a','b','c'].map(m=>imagePolicy(profile,m).maxPixels),[699392,1572864,4194304]);
  assert.equal(imagePolicy({...profile,requestImagePixelBudget:12345},'a').maxPixels,12345);
  const pricing=basaltPricing(imagePolicy(profile,'a'),()=>assert.fail(),()=>'',()=>'omitted');
  assert.deepEqual(pricing.priceImages([{attachment:{}},{attachment:{},offloaded:true}]).map(p=>p.visualTokens),[16384,0]);
  assert.equal(requestStats({messages:[{content:[{type:'image',attachment:{width:3072,height:2048}}]}]}).visualTokens,6144);
});

test('real native meter and Planner use projected prices for three images, still reject oversized current input',async t=>{
  const {basaltPricing}=await import('../vision-budget.mjs');
  const {requestImageDimensions}=await import('@deepseek-ai/dsh-attachment');
  const {agent,adapter,send,meter}=await fixture(t,{admission:true,visual:true,tool:true});
  const pricing=basaltPricing({maxBytes:1048576},r=>requestImageDimensions(r.width,r.height,699392),()=>'preview',()=>'omitted');
  adapter.imageRequestPricing=()=>pricing;
  const images=['a','b','c'].map(name=>{const b=testImage(name);Object.assign(b.attachment,{width:1536,height:1024});return b;});
  await send('Compare fixtures.',1,'史'.repeat(8300),'completed',images);
  const last=adapter.calls.at(-1),stats=requestStats(last,pricing);
  assert.equal(stats.visualTokens,2016);
  assert.equal(stats.toolResults,1);assert.equal(stats.toolCalls,1);
  assert.ok(meter.measure(agent.session).nodes.some(n=>n.tokens>=2016&&n.tokens<3000));
  const before=adapter.calls.length;
  await send('巨'.repeat(16000),2,'','error',images);
  assert.equal(adapter.calls.length,before);
});

test('soft no-gain refresh is suppressed across tool steps and new input restores eligibility',async t=>{
  let attempts=0;
  const {send,adapter}=await fixture(t,{auto:true,admission:true,tool:true,refreshSnapshot:true,noGain:async()=>{attempts++;return false;}});
  await send('First input',1,'旧'.repeat(10900));
  assert.equal(adapter.calls.length,2);
  assert.equal(attempts,1);
  await send('Second input',2,'新'.repeat(10900));
  assert.ok(attempts>1);
});

test('native auto NOT_SMALLER suppresses repeated calls on unchanged region until region grows or hard pressure occurs',async t=>{
  let hugeSummary=true;
  const {agent,adapter,send,meter}=await fixture(t,{window:16384,auto:true,admission:true});
  const origStream=adapter.stream.bind(adapter);
  adapter.stream=async function*(options){
    const summary=options.purpose==='compaction'||options.messages.at(-1)?.content.some(b=>b.type==='text'&&b.text.includes('acting as a compaction engine'));
    if(summary&&hugeSummary){
      adapter.summaries.push(options);
      yield {type:'block-start',index:0,blockType:'text'};
      yield {type:'block-end',index:0,block:{type:'text',text:'Bloated non-shrinking summary. '.repeat(2600)}};
      yield {type:'finish',reason:{kind:'stop'}};
      return;
    }
    yield* origStream(options);
  };
  const big='Synthetic context block. '.repeat(160),med='Synthetic context block. '.repeat(50);
  // Cross native auto threshold (10240) while staying below the 14080 hard limit.
  let n=1;
  while(n<=12&&meter.measure(agent.session).totalTokens<9900)await send('Turn '+n+' '+big,n++);
  while(n<=20&&meter.measure(agent.session).totalTokens<10240)await send('Step '+n+' '+med,n++);
  await send('First over-threshold turn',n++);
  const afterFirst=adapter.summaries.length;
  assert.ok(afterFirst>0,'native auto compaction must have been attempted');
  // Next short turn keeps the exact same compactable region under soft pressure: native auto must be suppressed.
  await send('Short follow-up turn',n++);
  assert.equal(adapter.summaries.length,afterFirst,'unchanged region is suppressed across turns under soft pressure');
  // Adding enough content to expand the compactable region or reach hard pressure re-enables compaction.
  hugeSummary=false;
  for(let i=0;i<6&&adapter.summaries.length===afterFirst;i++)await send('Grow '+i+' '+big,n++);
  assert.ok(adapter.summaries.length>afterFirst,'region growth or hard pressure restores native compaction');
  assert.ok(agent.session.surface.replaceGeneration>0,'compaction succeeds once summary shrinks');
});
