export function preprocess(text, stopwords) {
  const stop=new Set(stopwords);
  return text.replace(/[^a-zA-Z\s]/g,"").toLowerCase().split(/\s+/).filter(w=>w.length>=2&&!stop.has(w));
}
export function classify(text, model) {
  if(typeof text!=="string"||!text.trim()||text.length>2000)throw Error("Enter 1–2,000 characters.");
  if(model?.schema!==1||!Array.isArray(model.class_log_prior))throw Error("Invalid model bundle.");
  const tokens=preprocess(text,model.stopwords), scores=[...model.class_log_prior];
  let matched=0;
  for(const token of tokens){if(!Object.hasOwn(model.weights,token))continue;const w=model.weights[token];scores[0]+=w[0];scores[1]+=w[1];matched++}
  if(!matched)return {label:null,probabilities:null,matched,total:tokens.length,decision:"insufficient vocabulary"};
  const max=Math.max(...scores),a=Math.exp(scores[0]-max),b=Math.exp(scores[1]-max), probabilities=[a/(a+b),b/(a+b)];
  const label=probabilities[1]>probabilities[0]?1:0;
  return {label,probabilities,matched,total:tokens.length,decision:matched<2||Math.max(...probabilities)<0.65?"uncertain":"review suggested"};
}
