// Query-only routing policy. No labels, test queries, outcomes, or client records enter this selection.
export function adaptiveRoute(query,action="search"){
 if(typeof query!=="string"||!query.trim())throw Error("Query required");
 const q=query.trim(),sectionGraph=/\b(?:sections?|sec\.?|s\.)\s*(?:7[0-5])\b/i.test(q);
 const relation=/\b(?:related|relationship|link(?:ed|s|ing)?|cross[- ]reference|connect(?:ed|ion)?|cite[ds]?|citing|statute|contract act|precedent)\b/i.test(q);
 const exact=/["“][^"”\n]{3,}["”]|\b(?:sections?|articles?|rules?|sec\.?|s\.)\s*\d+[a-z]?\b|\b(?:AIR|SCC|SCR|SCC OnLine|ILR)\b[^\n]*\d|\b\d{4}\s+\w+\s+\d+\b|\b[\p{L}][\p{L}.\-]+\s+v(?:s)?\.?\s+[\p{L}]/iu.test(q);
 const conceptual=/^(?:what|why|how|when|whether|can|could|does|is|are|explain|describe|under what|in what)\b/i.test(q)&&q.split(/\s+/).length>=4;
 const base=exact?"sparse":conceptual?"dense":"hybrid";
 const reason=exact?"Explicit citation, numbered provision, case name or quoted phrase: prioritize lexical matching.":conceptual?"Conceptual natural-language question without a recognized exact citation: prioritize semantic embedding similarity.":"Mixed or ambiguous query: combine lexical and semantic rankings.";
 if(action==="rerank-word"||action==="rerank-char")return {method:"hybrid",engine:"hybrid + trained reranker",reason:"The trained reranker uses its existing fixed top-20 hybrid candidate pool.",policy:"adaptive-v1",path:action==="rerank-word"?"/v1/rerank/word_only":"/v1/rerank/word_char"};
 if(action==="graph"||(action==="search"&&sectionGraph&&relation))return {method:"hybrid",engine:"graph + hybrid",reason:action==="graph"?"Graph view explicitly requested; the existing graph uses hybrid retrieval and only source-backed links.":"Numbered contract section 70–75 plus a relationship/citation cue: use the installed source-backed graph with hybrid retrieval.",policy:"adaptive-v1",path:"/v1/graph"};
 if(action==="answer"&&sectionGraph&&relation)return {method:"hybrid",engine:"hybrid",reason:"Graph-related query, but grounded answer endpoint uses passage retrieval only; choose hybrid without graph expansion.",policy:"adaptive-v1",path:"/v1/answer"};
 if(!["search","answer"].includes(action))throw Error("Unknown adaptive operation");
 return {method:base,engine:base,reason,policy:"adaptive-v1",path:"/v1/"+action};
}
