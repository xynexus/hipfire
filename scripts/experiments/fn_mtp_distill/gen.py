#!/usr/bin/env python3
"""Greedy FN responses from the live server for MTP-head self-distillation."""
import json, sys, time, urllib.request, os
URL = os.environ.get("BENCH_URL", "http://127.0.0.1:11435") + "/v1/chat/completions"
MODEL = sys.argv[1]; out = sys.argv[2]
done = set()
if os.path.exists(out):
    done = {json.loads(l)['i'] for l in open(out)}
P = [json.loads(l) for l in open('prompts.jsonl')]
with open(out, 'a') as fo:
    for p in P:
        if p['i'] in done: continue
        think = p['i'] % 5 == 4   # 20% with reasoning on
        body = {"model": MODEL, "stream": False, "temperature": 0, "max_tokens": 1024 if think else 512,
                "chat_template_kwargs": {"enable_thinking": think},
                "messages": [{"role": "user", "content": p['prompt']}]}
        t = time.time()
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"content-type": "application/json"}), timeout=1800))
        except Exception as e:
            print('ERR', p['i'], e, flush=True); time.sleep(5); continue
        msg = r['choices'][0]['message']
        fo.write(json.dumps({'i': p['i'], 'src': p['src'], 'think': think, 'prompt': p['prompt'],
            'content': msg.get('content') or '', 'reasoning': msg.get('reasoning_content') or msg.get('reasoning') or '',
            'usage': r.get('usage'), 'wall': round(time.time() - t, 2)}) + '\n'); fo.flush()
