import json, sys, time, urllib.request
U="http://127.0.0.1:8099"
import os
E=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","exp1","")
tools=open(E+"tools.json").read(); call=open(E+"call.txt").read(); res=open(E+"result.txt").read()
def post(path, body):
    r=urllib.request.Request(U+path, data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())
def run(cache, n_predict=23, turns=18, label=""):
    # clear slot cache by sending an unrelated prompt
    post("/completion", {"prompt":"x","n_predict":1,"cache_prompt":False,"id_slot":0})
    tot_p=tot_g=0; tok_p=0; rows=[]
    hist=tools
    for t in range(1,turns+1):
        hist += res if t==1 else call+res
        w=time.time()
        r=post("/completion", {"prompt":hist,"n_predict":n_predict,"cache_prompt":cache,"id_slot":0,"temperature":0})
        w=time.time()-w
        tm=r["timings"]
        tot_p+=tm["prompt_ms"]; tot_g+=tm["predicted_ms"]; tok_p+=tm["prompt_n"]
        rows.append((t, r.get("tokens_evaluated"), tm["prompt_n"], round(tm["prompt_ms"]), round(tm["predicted_ms"]), round(w*1000)))
    print(label, "cache=",cache, "n_predict=",n_predict)
    for r in (rows[0],rows[1],rows[9],rows[17]): print("  turn %d ctx=%s prefill_tok=%d prefill=%dms decode=%dms wall=%dms"%r)
    print("  TOTAL prefill=%.1fs decode=%.1fs sum=%.1fs prefill_tokens=%d"%(tot_p/1000,tot_g/1000,(tot_p+tot_g)/1000,tok_p))
    return (tot_p+tot_g)/1000
a=run(False,label="A discard")
b=run(True,label="B reuse")
c=run(True,n_predict=3,label="C reuse + 3-token call")
print("A/B=%.1fx  B/C=%.2fx"%(a/b,b/c))
