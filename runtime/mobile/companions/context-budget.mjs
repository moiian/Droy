import { randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, appendFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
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
export const historyBudget=(window,cap=2048)=>smallWindow(window)?Math.max(512,Math.floor((window-cap)*0.4)):undefined;
// Unknown visual tokenizer fallback, not exact model tokenization.
export const imageEstimate=2048;
export const imageAllowance=(window,cap=2048)=>smallWindow(window)?Math.max(1,Math.floor((window-cap)*0.35/imageEstimate)):undefined;
export function replyImageIds(messages,{targetId,inFlightIds=[],window,cap}={}){
  const limit=imageAllowance(window,cap);
  if(limit===undefined)return null;
  const latest=messages.findLast(m=>m.role==='user')?.id;
  const preferred=new Set([targetId,latest,...inFlightIds]);
  const ids=new Set();
  const images=m=>(m.attachments??[]).filter(a=>a.mediaType?.startsWith('image/'));
  for(const m of messages)if(preferred.has(m.id))for(const a of images(m))ids.add(a.id);
  for(const m of [...messages].reverse())for(const a of images(m))if(ids.size<limit)ids.add(a.id);
  return ids;
}
// Summary calls have independent completion and reasoning budgets. Only
// select reasoning efforts that the exact adapter route actually declares.
export function summaryReasoningEffort(info) {
  return ['low','minimal','off'].find(id=>info?.reasoning?.efforts?.some(e=>e.id===id));
}
export function smallWindowControls(controls,info,kind='planner',summaryAttempt=0) {
  const window=info?.context?.contextWindow;
  if(controls.reasoningEffort!==undefined && (!['planner','replyer','proactive'].includes(kind)
    || !info?.reasoning?.efforts?.some(e=>e.id===controls.reasoningEffort))) {
    const {reasoningEffort,...rest}=controls;
    controls=rest;
  }
  if(kind==='conversation-summary') {
    const effort=summaryReasoningEffort(info);
    const maxTokens=Number.isSafeInteger(window)&&window>0
      ? Math.max(1,Math.min(Math.floor(window/4),window<=16384&&!summaryAttempt?3072:4096))
      : Math.min(controls.maxTokens??info?.defaultMaxTokens??3072,4096);
    return {...controls,maxTokens,...(effort?{reasoningEffort:effort}:{})};
  }
  if(!smallWindow(window)||!['planner','replyer'].includes(kind))return controls;
  return {...controls,maxTokens:controls.maxTokens??info.defaultMaxTokens??2048};
}

// DSH compaction/end.error is a rendered error chain, not an Error object.
// Classify exact known failure families, without logging its private text.
export function compactionErrorCode(error) {
  const code=error?.code;
  if(['MAX_TOKENS','CONTEXT_WINDOW_EXCEEDED','ABORTED','UNSUPPORTED_CONTENT','EMPTY_RESPONSE'].includes(code))return code;
  const detail=typeof error==='string'?error:typeof error?.message==='string'?error.message:'';
  if(detail.startsWith('summarization truncated at the token cap'))return 'MAX_TOKENS';
  if(detail.startsWith('summary is not smaller than the shadowed content'))return 'COMPACTION_NOT_SMALLER';
  if(detail.startsWith('summarization produced no text summary content'))return 'COMPACTION_EMPTY_SUMMARY';
  if(detail.startsWith('compaction: session surface changed')||detail.startsWith('compaction: selected surface changed')||detail.startsWith('compaction: the selected span'))return 'COMPACTION_SURFACE_CHANGED';
  if(detail.startsWith('compactRegion:')&&detail.includes('not a balanced boundary'))return 'COMPACTION_UNBALANCED';
  if(detail.startsWith('compactRegion: no open turn'))return 'COMPACTION_NO_TURN';
  if(detail==='CONTEXT_WINDOW_EXCEEDED'||detail.startsWith('Context admission exceeded'))return 'CONTEXT_WINDOW_EXCEEDED';
  return 'unknown';
}
export function plannerContextText(context) {
  if(!context.summaryState)return JSON.stringify(context);
  const {summary,...canonical}=context;
  return JSON.stringify(canonical);
}
export function replyVisualCapability(options,prepared) {
  if(options.enableVisualMessage===false)return 'disabled';
  if(prepared.inputModalities!==undefined)return prepared.inputModalities.includes('image')?'image':'text';
  return options.enableVisualMessage===true?'explicit':'unknown';
}
export function requestStats(request,pricing) {
  const blocks=(request.messages??[]).flatMap(m=>m.content??[]).filter(b=>b.type==='image');
  const prices=pricing?.priceImages(blocks);
  let imageIndex=0,visualTokens=0,targetWidth=0,targetHeight=0;
  let estimatedInput=textEstimate(request.system??'')+16,images=0,toolResults=0,toolCalls=0,snapshots=0,snapshotTokens=0;
  for(const m of request.messages??[]) {
    let cost=8;
    for(const block of m.content??[]) {
      if(block.type==='image'){
        const price=prices?.length===blocks.length?prices[imageIndex]:undefined;imageIndex++;
        // Unknown routes have no universal ceiling. Keep the historical floor
        // and reserve more for large sources without guessing their encoder.
        const pixels=block.attachment?.width*block.attachment?.height;
        const fallback=Number.isFinite(pixels)?Math.max(imageEstimate,Math.ceil(pixels/1024)):imageEstimate;
        const visual=block.offloaded===true?0:Number.isFinite(price?.visualTokens)&&price.visualTokens>0?price.visualTokens:fallback;
        targetWidth=Math.max(targetWidth,price?.targetWidth??0);
        targetHeight=Math.max(targetHeight,price?.targetHeight??0);
        if(!block.offloaded)images++;
        visualTokens+=visual;cost+=visual+Math.max(32,textEstimate(price?.text??''));continue;
      }
      if(block.type==='tool-call')toolCalls++;
      cost+=8+textEstimate(typeof block.text==='string'?block.text:JSON.stringify(block));
    }
    if(m.role==='tool')toolResults++;
    if(m.source?.kind==='runtime-context'&&m.source.sections?.some(s=>s.name==='droy:shared-conversation')){snapshots++;snapshotTokens+=cost;}
    estimatedInput+=cost;
  }
  estimatedInput+=request.tools?.length?jsonEstimate(request.tools):0;
  return {estimatedInput,images,visualTokens,targetWidth,targetHeight,pricing:pricing?.source??(pricing?"native":"fallback"),toolResults,toolCalls,snapshots,snapshotTokens};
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
const events=new Set(['startup','receive','enqueue','flush','dispatch','delivery','learning-start','learning-queued','request-start','request-end','admission','pressure-compaction','request-retry','compaction/start','compaction/end','restore','turn-end','image-offload','pressure-decision','retry-input-dedup']);
const kinds=new Set(['planner','replyer','conversation-summary','compaction','memory-learning','memory-recall','expression-selection','sticker-selection','proactive','unknown']);
const finishKinds=new Set(['stop','tool-calls','max-tokens','error','aborted','completed','blocked','cancelled','unknown']);
const errorCodes=new Set(['LEGACY_STEP','SessionPersistenceCorruptionError','SessionPersistenceNotFoundError','SessionFormatUnsupportedError','COMPANION_MODEL_REQUIRED','COMPANION_CANCELLED','COMPANION_SESSION_CONFLICT','INVALID_CREDENTIAL','AbortError','CONTEXT_WINDOW_EXCEEDED','DROY_CONTEXT_PRESSURE','DROY_IMAGE_PRESSURE','COMPANION_CONTEXT_WINDOW_EXCEEDED','COMPANION_MODEL_FAILED','MAX_TOKENS','COMPANION_MODEL_MAX_TOKENS','ABORTED','TIMEOUT','EMPTY_RESPONSE','COMPANION_CONTEXT_COMPACTION_STALLED','COMPANION_CONTEXT_SOURCE_TOO_LARGE','COMPANION_LEARNING_STALE','COMPANION_INVALID_LEARNING','COMPANION_SUMMARY_RETRY_LATER','COMPANION_LEARNING_SOURCE_REQUIRED','COMPANION_LEARNING_STATE_LIMIT','COMPACTION_NOT_SMALLER','COMPACTION_EMPTY_SUMMARY','COMPACTION_SURFACE_CHANGED','COMPACTION_UNBALANCED','COMPACTION_NO_TURN','UNSUPPORTED_CONTENT']);
const numericFields=['committed','draftParts','targetWidth','targetHeight','turn','step','window','outputCap','estimatedInput','nativeEstimate','threshold','images','visualTokens','toolResults','toolCalls','snapshots','snapshotTokens','inputTokens','outputTokens','cacheReadTokens','cacheWriteTokens','totalTokens','before','after','pending','delivered','elapsedMs','offloadedImages','pressureAttempts','retiredInputs','reasoningChars','textChars','requestedImages','verifiedImages'];
const safeError=value=>errorCodes.has(value)?value:'unknown';
export function createContextTrace(home=process.env.DSH_HOME) {
  const directory=home?join(home,'logs'):null,marker=directory?join(directory,'context-trace.enabled'):null;
  const file=directory?join(directory,'context-trace.jsonl'):null,sessionIds=new Map(),routes=new Map();
  let serial=0;const origin=Date.now();
  const enabled=()=>!!marker&&existsSync(marker);
  function alias(map,key) {
    if(key==null)return undefined;
    if(!map.has(key))map.set(key,randomUUID());
    return map.get(key);
  }
  function emit(event,session,fields={}) {
    if(!enabled()||!events.has(event))return;
    try {
      const entry={event,session:alias(sessionIds,session),time:Date.now(),relativeMs:Date.now()-origin};
      if(['basalt','native','fallback'].includes(fields.pricing))entry.pricing=fields.pricing;
      if(['activePending','profile','workspace','resolve','agent','resume','mount','create','bind','updateState','dispatch'].includes(fields.stage))entry.stage=fields.stage;
      if(kinds.has(fields.kind))entry.kind=fields.kind;
      if(finishKinds.has(fields.finish))entry.finish=fields.finish;
      if(fields.error!==undefined)entry.error=safeError(fields.error);
      if(['off','minimal','low','medium','high','xhigh','max','default'].includes(fields.reasoningEffort))entry.reasoningEffort=fields.reasoningEffort;
      if(['image','text','disabled','explicit','unknown'].includes(fields.visualCapability))entry.visualCapability=fields.visualCapability;
      if(typeof fields.request==='number')entry.request=fields.request;
      if(fields.route!==undefined)entry.route=alias(routes,fields.route);
      if(typeof fields.recovery==='boolean')entry.recovery=fields.recovery;
      if(typeof fields.hasUsage==='boolean')entry.hasUsage=fields.hasUsage;
      for(const key of ['existing','ready','chatQuiet','globalQuiet','compactorAvailable','autoEnabled','stepAvailable','hard','nativeProgress','sharedProgress'])if(typeof fields[key]==='boolean')entry[key]=fields[key];
      if(['no-step','retry-limit','auto-disabled','no-compactor','recover','shared-failed','no-progress'].includes(fields.decision))entry.decision=fields.decision;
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
    const shared={kind:kinds.has(kind)?kind:'unknown',request:requestId,route:JSON.stringify([request.provider,request.model]),reasoningEffort:request.reasoningEffort??'default',...meta};
    emit('request-start',session,{...requestStats(request),...shared,outputCap:request.maxTokens});
    let usage,finish='unknown',error,reasoningChars=0,textChars=0;
    try {
      for await(const chunk of next()) {
        if(chunk.type==='usage')usage=chunk.usage;
        if(chunk.type==='reasoning-delta'&&typeof chunk.text==='string')reasoningChars+=chunk.text.length;
        if(chunk.type==='text-delta'&&typeof chunk.text==='string')textChars+=chunk.text.length;
        if(chunk.type==='finish'){finish=chunk.reason?.kind;error=chunk.reason?.failure?.code;}
        yield chunk;
      }
    }catch(cause){error=cause?.code??'unknown';finish='error';throw cause;}
    finally {emit('request-end',session,{...shared,finish,error,...Object.fromEntries(numericFields.filter(key=>usage&&Object.hasOwn(usage,key)).map(key=>[key,usage[key]])),hasUsage:!!usage,reasoningChars,textChars,elapsedMs:Date.now()-started});}
  }
  return {enabled,emit,stream};
}
