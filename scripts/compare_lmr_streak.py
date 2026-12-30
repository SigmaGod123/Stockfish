"""Compare master, PV-only n=4 and all-node n=3 on every benchmark position, averaged over hash sizes."""
from tune_lmr_streak import *
E=ROOT/'src'/'stockfish'; fens=[f for i,f in enumerate(bench_fens()) if i not in (47,48)]
C={"master":{}, "PV n=4":{"SF_LMR_STREAK":"4","SF_LMR_STREAK_PV":"1"}, "all n=3":{"SF_LMR_STREAK":"3"}}
def chunks(fn):
    K=20; parts=[list(range(i,len(fens),K)) for i in range(K)]
    with ThreadPoolExecutor(4) as pool: rs=list(pool.map(lambda ix: fn([fens[i] for i in ix]),parts))
    out=[None]*len(fens)
    for ix,r in zip(parts,rs):
        for i,x in zip(ix,r): out[i]=x
    return out
def nodes_run(fs,n,ex,h):
    env={k:v for k,v in os.environ.items() if not k.startswith("SF_LMR_")}; env.update(ex)
    p=subprocess.Popen([str(E)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env); out=[]
    p.stdin.write(f"setoption name Hash value {h}\n")
    for f in fs:
        p.stdin.write(f"ucinewgame\nposition fen {f}\ngo nodes {n}\n"); p.stdin.flush()
        while True:
            l=p.stdout.readline(); assert l
            if l.startswith("bestmove"): out.append(l.split()[1]); break
    p.stdin.write("quit\n"); p.stdin.flush(); p.wait(); return out
def ci(v): 
    m=statistics.mean(v); e=1.96*statistics.stdev(v)/math.sqrt(len(v)); return m,m-e,m+e
H=(16,20,24)
R={c:[chunks(lambda f: run(E,f,19,ex,h)[0]) for h in H] for c,ex in C.items()}
print(f"NODES: {len(fens)} positions, hash sizes {H}")
for d in range(15,20):
    L={c:[statistics.mean(math.log(r[i][d][0]) for r in rs) for i in range(len(fens))] for c,rs in R.items()}
    for c in list(C)[1:]:
        m,lo,hi=ci([a-b for a,b in zip(L[c],L["master"])])
        print(f" depth {d} {c}: per position {math.exp(m)-1:+.1%} [{math.exp(lo)-1:+.1%},{math.exp(hi)-1:+.1%}]")
    T=[sum(r[i][d][0] for i in range(len(fens))) for r in R["master"]]; 
    for c in C: print(f"   totals {c}:",[sum(r[i][d][0] for i in range(len(fens))) for r in R[c]])
sys.stdout.flush()
ref={c:chunks(lambda f: run(E,f,23,ex,256)[0]) for c,ex in C.items()}
mv={c:[r.get(23,(0,None))[1] for r in rs] for c,rs in ref.items()}
ok=[i for i in range(len(fens)) if len({mv[c][i] for c in C})==1]
print(f"EQUAL NODES: {len(ok)} positions where all three depth-23 references agree",flush=True)
for N,HS in ((300000,(16,20,24,28)),(1000000,(16,24))):
    S={c:[[m==mv["master"][i] for i,m in enumerate(chunks(lambda f: nodes_run(f,N,ex,h)))] for h in HS] for c,ex in C.items()}
    A={c:[statistics.mean(s[i] for s in ss) for i in ok] for c,ss in S.items()}
    for c in C:
        per=[sum(s[i] for i in ok) for s in S[c]]
        m,lo,hi=ci([a-b for a,b in zip(A[c],A["master"])]) if c!="master" else (0,0,0)
        print(f" {N} nodes {c}: {statistics.mean(A[c]):.1%} per-hash {per} diff {m:+.1%} [{lo:+.1%},{hi:+.1%}]",flush=True)
