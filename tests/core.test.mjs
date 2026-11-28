import test from "node:test";import assert from "node:assert/strict";import{readFileSync}from"node:fs";import{classify,preprocess}from"../public/core.mjs";
const model=JSON.parse(readFileSync(new URL("../public/model.json",import.meta.url)));
const fixtures=JSON.parse(readFileSync(new URL("./parity.json",import.meta.url)));
test("sklearn parity on neutral fixtures",()=>{for(const f of fixtures){const r=classify(f.text,model);if(r.matched){assert.ok(Math.abs(r.probabilities[0]-f.probabilities[0])<1e-9);assert.ok(Math.abs(r.probabilities[1]-f.probabilities[1])<1e-9)}}});
test("invalid and unknown input",()=>{assert.throws(()=>classify("",model));assert.throws(()=>classify("x".repeat(2001),model));assert.equal(classify("qzxzunknownwordxyz",model).label,null);assert.equal(classify("12345",model).label,null)});
test("original model and holdout integrity",()=>{assert.equal(model.model,"CountVectorizer + MultinomialNB");assert.equal(model.metrics.training+model.metrics.holdout,model.metrics.rows);assert.equal(model.metrics.confusion_matrix.flat().reduce((a,b)=>a+b),model.metrics.holdout);assert.ok(Object.keys(model.weights).length>100);assert.ok(model.metrics.report["1"].support>0)});
test("negation preserved",()=>assert.deepEqual(preprocess("Not good!",model.stopwords),["not","good"]));
