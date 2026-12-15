import test from 'node:test';
import assert from 'node:assert/strict';
import {smallWindowControls,compactionErrorCode,plannerContextText,replyVisualCapability} from '../companions/context-budget.mjs';

test('summary-specific cap and declared reasoning controls preserve ordinary output',()=>{
  const model={context:{contextWindow:16384},defaultMaxTokens:2048,reasoning:{efforts:[{id:'off'},{id:'high'}]}};
  assert.deepEqual(smallWindowControls({maxTokens:2048,reasoningEffort:'high'},model,'conversation-summary'),{maxTokens:3072,reasoningEffort:'off'});
  assert.equal(smallWindowControls({},model,'conversation-summary',1).maxTokens,4096);
  assert.deepEqual(smallWindowControls({maxTokens:4096,reasoningEffort:'high'},model,'replyer'),{maxTokens:4096,reasoningEffort:'high'});
  assert.deepEqual(smallWindowControls({}, {context:{contextWindow:8192}},'conversation-summary'),{maxTokens:2048});
});
test('native compaction error chains get safe, specific categories',()=>{
  assert.equal(compactionErrorCode('summary is not smaller than the shadowed content (500 estimated framed tokens >= 200)'),'COMPACTION_NOT_SMALLER');
  assert.equal(compactionErrorCode('summarization produced no text summary content'),'COMPACTION_EMPTY_SUMMARY');
  assert.equal(compactionErrorCode('summarization truncated at the token cap (incomplete checkpoint)'),'MAX_TOKENS');
  assert.equal(compactionErrorCode('private message or credential'),'unknown');
});
test('Planner uses one sourced summary while the stored/rendered prose survives',()=>{
  const context={summary:'Fictional summary',summaryState:{topics:[{text:'Fictional summary',sourceIds:['m1']}]},messages:[]};
  assert.equal(JSON.parse(plannerContextText(context)).summary,undefined);
  assert.deepEqual(JSON.parse(plannerContextText(context)).summaryState,context.summaryState);
  assert.equal(context.summary,'Fictional summary');
});
test('visual gate follows exact route metadata, never assumes unknown or text-only supports pixels',()=>{
  assert.equal(replyVisualCapability({}, {inputModalities:['text','image']}),'image');
  assert.equal(replyVisualCapability({enableVisualMessage:true},{inputModalities:['text']}),'text');
  assert.equal(replyVisualCapability({},{}),'unknown');
  assert.equal(replyVisualCapability({enableVisualMessage:false},{inputModalities:['image']}),'disabled');
});
