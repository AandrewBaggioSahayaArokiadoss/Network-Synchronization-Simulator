"""Network Synchronization Laboratory — terminal interface.
Run: python network_synchronization.py
Edit the model and custom coupling functions below.
"""
import csv, json, inspect, math, time, warnings
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.integrate import solve_ivp
from scipy.spatial.distance import pdist
from scipy.sparse import csr_matrix
# Terminal fallback: use the Matplotlib backend to show figures.
def display(obj):
    if hasattr(obj, 'savefig'): plt.show()
    else: print(obj)
np.set_printoptions(precision=16, suppress=False, linewidth=120)

# Change these values and the function below for a new model.
MODEL_NAME = "Rössler"
DIM = 3
PARAMS = {"a": 0.2, "b": 0.2, "c": 5.7}
DEFAULT_CENTER = [1.0, 0.0, 0.0]
DEFAULT_BURN_IN = 200.0

# t is solver time; x is one node, never the entire network.
def dynamics(t, x):
    a, b, c = (PARAMS[k] for k in ("a", "b", "c"))
    # Unpack coordinates in the same order used by the initial state.
    x1, x2, x3 = x
    return np.array([-x2-x3, x1+a*x2, b+x3*(x1-c)], dtype=float)

CUSTOM_COUPLING_PARAMS = {"gain": 1.0}

def custom_output(x):
    # Example nonlinear output: replace as needed.
    return CUSTOM_COUPLING_PARAMS["gain"] * np.sin(x)

def custom_pairwise(receiver, sender):
    # Example nonlinear diffusive pair interaction: replace as needed.
    return CUSTOM_COUPLING_PARAMS["gain"] * np.tanh(sender - receiver)

# Each tuple stores (sender, receiver, positive weight); these are the five research examples.
PRESETS = {
    "arborescence": [(1,2,1.2),(1,3,1.2),(2,4,1.6),(2,5,1.6),(3,6,1.6),(4,7,2.),(5,8,2.),(6,9,2.),(7,10,2.4)],
    "dag": [(1,2,1.2),(1,3,1.2),(2,4,1.2),(3,4,.1),(2,5,1.6),(3,6,1.6),(4,7,1.6),(5,7,.1),(6,8,2.),(7,9,2.),(8,9,.1),(9,10,2.4),(4,10,.1)],
    "cycle": [(10,1,1e-7),(1,2,1.2),(2,3,1.6),(3,4,1.6),(4,5,2.),(5,6,2.),(6,7,2.4),(7,8,2.4),(8,9,2.8),(9,10,2.8)],
    "strong": [(8,1,1e-6),(1,2,1.2),(2,3,1.6),(3,4,1.6),(4,5,2.),(5,6,2.),(6,7,2.4),(7,8,2.4),(1,9,1.2),(9,10,1.6),(10,5,1e-6)],
    "two-sccs": [(4,1,1e-6),(1,2,1.2),(2,3,1.5),(3,4,1.5),(1,5,2.),(10,5,1e-6),(5,6,2.),(6,7,2.3),(7,8,2.3),(8,9,2.6),(9,10,2.6)],
}

def make_graph(n, edges):
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Vertex count must be a positive integer.")
    # Add all nodes before adding arcs so isolated nodes are not lost.
    G = nx.DiGraph(); G.add_nodes_from(range(1, n+1))
    for u, v, w in edges:
        if not (float(u).is_integer() and float(v).is_integer()):
            raise ValueError("Vertex labels must be integers.")
        u, v, w = int(u), int(v), float(w)
        if u not in G or v not in G or u == v:
            raise ValueError(f"Invalid arc {u}->{v}: labels 1..{n}; no self-loops.")
        if not np.isfinite(w) or w <= 0 or G.has_edge(u,v):
            raise ValueError(f"Invalid/duplicate arc {u}->{v}; require finite positive weights.")
        G.add_edge(u,v,weight=w)
    return G

def graph_from_matrix(A):
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or len(A)==0:
        raise ValueError("Adjacency matrix must be nonempty and square.")
    if not np.isfinite(A).all() or np.any(A<0) or np.any(np.diag(A)!=0):
        raise ValueError("Matrix must be finite, nonnegative, and have zero diagonal.")
    # Nonzero A[v,u] represents u -> v, not v -> u.
    return make_graph(len(A), [(u+1,v+1,A[v,u]) for v,u in zip(*np.nonzero(A))])

def analyze_graph(G, root=None):
    # Contract strongly connected components into an acyclic graph.
    C = nx.condensation(G)
    roots = sorted([sorted(C.nodes[k]["members"]) for k in C if C.in_degree(k)==0])
    weak = sorted([sorted(c) for c in nx.weakly_connected_components(G)])
    rooted = len(roots)==1
    if rooted:
        root = roots[0][0] if root is None else root
        if root not in roots[0]: raise ValueError("Root must belong to the unique root SCC.")
        # Outgoing breadth-first traversal selects n-1 actual arcs.
        pairs = list(nx.bfs_edges(G, root, sort_neighbors=sorted))
        assert len(pairs)==len(G)-1
        kind = "spanning out-arborescence"
    else:
        root = None; pairs = []
        # Use a weak forest only when an out-arborescence is impossible.
        U = G.to_undirected()
        for comp in weak:
            for u,v in nx.bfs_edges(U,comp[0],sort_neighbors=sorted):
                pairs.append((u,v) if G.has_edge(u,v) else (v,u))
        kind = "weak spanning forest (not an out-arborescence)"
    return dict(rooted=rooted, root_sccs=roots, weak_components=weak,
                sccs=sorted([sorted(c) for c in nx.strongly_connected_components(G)]),
                root=root, pairs=pairs, kind=kind)

def adjacency(G):
    # Sparse receiver-row / sender-column matrix, node order 1..n.
    return csr_matrix(nx.to_scipy_sparse_array(G, nodelist=sorted(G), weight="weight", format="csr").T)

def laplacian(G):
    A = adjacency(G)
    from scipy.sparse import diags
    return csr_matrix(diags(np.asarray(A.sum(axis=1)).ravel())-A)

def graph_plot(G, pairs=(), ax=None):
    if ax is None: _,ax=plt.subplots(figsize=(7,5))
    # Fix the random seed so graph layouts are reproducible.
    pos=nx.spring_layout(G,seed=19)
    nx.draw_networkx(G,pos,ax=ax,node_color="#e3e9f0",edgecolors="#202020",
                     arrows=True,arrowsize=18,node_size=600,connectionstyle="arc3,rad=0.08")
    selected=[e for e in pairs if G.has_edge(*e)]
    if selected:
        nx.draw_networkx_edges(G,pos,edgelist=selected,ax=ax,edge_color="#1565a5",width=2.4,
                               arrows=True,arrowsize=18,node_size=600,connectionstyle="arc3,rad=0.08")
    if G.number_of_edges()<=30:
        labels={e:f"{G.edges[e]['weight']:.6g}" for e in G.edges}
        nx.draw_networkx_edge_labels(G,pos,edge_labels=labels,ax=ax,font_size=8)
    ax.set_title("Weighted digraph (blue = monitored arcs)"); ax.set_axis_off()
    return ax

@dataclass
class Settings:
    sigma: float = 1.0
    mode: str = "time"             # time or tolerance
    end_time: float = 200.0
    tolerance: float = 1e-10
    hold_time: float = 5.0
    sample_dt: float = 0.05
    batch_duration: float = 10.0
    checkpoints: tuple = ()
    solver: str = "DOP853"
    rtol: float = 1e-11
    atol: float = 1e-13
    max_step: float = np.inf
    state_limit: float = 1e9
    wall_seconds: float = 600.0
    plot_floor: float = 1e-16
    max_samples: int = 200000
    architecture: str = "diffusive"  # or "linear" (adjacency-based)

@dataclass
class Result:
    times: np.ndarray
    states: np.ndarray             # (time, node, coordinate)
    pairs: list
    pair_distances: np.ndarray     # (time, pair)
    diameter: np.ndarray
    rms: np.ndarray
    status: str
    settings: Settings
    graph: object
    metadata: dict
    @property
    def final_states(self): return self.states[-1].copy()
    @property
    def final_time(self): return float(self.times[-1])

def checked_vector(value, d, name):
    a=np.asarray(value,dtype=float)
    if a.shape!=(d,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must return a finite vector of shape ({d},); got {a.shape}.")
    return a

def coupling_functions(kind,d,B=None,H=None,g=None):
    if kind=="identity": return lambda x:x, None
    if kind=="first":
        def first(x):
            y=np.zeros(d); y[0]=x[0]; return y
        return first,None
    if kind=="tanh": return np.tanh,None
    if kind in ("matrix-output","linear"):  # legacy API alias for matrix output
        B=np.asarray(B,dtype=float)
        if B.shape!=(d,d) or not np.isfinite(B).all(): raise ValueError(f"B must be finite {d} x {d}.")
        return lambda x:B@x,None
    if kind=="custom-output" and callable(H): return H,None
    if kind=="custom-pairwise" and callable(g): return None,g
    raise ValueError("Unknown/missing coupling function.")

def make_rhs(G,d,f,H,g,sigma,deadline=np.inf,state_limit=np.inf,architecture="diffusive"):
    if architecture not in ("diffusive","linear"): raise ValueError("Unknown coupling architecture.")
    if architecture=="linear" and g is not None: raise ValueError("Custom pairwise coupling requires diffusive architecture.")
    # Precompute the coupling operator; rows are receivers and columns are senders.
    n=len(G); C=-laplacian(G) if architecture=="diffusive" else adjacency(G)
    arcs=[(u-1,v-1,w["weight"]) for u,v,w in G.edges(data=True)]
    def rhs(t,y):
        if time.monotonic()>(deadline() if callable(deadline) else deadline): raise RuntimeError("RHS wall-time safety limit reached.")
        # Undo solver flattening: one row per vertex, one column per state coordinate.
        X=y.reshape(n,d)
        if not np.isfinite(X).all() or np.max(np.abs(X))>state_limit:
            raise RuntimeError("Nonfinite state or state safety limit exceeded; no clipping performed.")
        # Evaluate the identical intrinsic model independently at each vertex.
        F=np.stack([checked_vector(f(t,x),d,"dynamics") for x in X])
        if H is not None:
            Y=np.stack([checked_vector(H(x),d,"H") for x in X])
            # Sparse multiplication aggregates incoming output vectors without forming a Kronecker matrix.
            F+=sigma*(C@Y)
        else:
            # General pairwise g cannot use a single output matrix; accumulate directly at each receiver.
            for u,v,w in arcs: F[v]+=sigma*w*checked_vector(g(X[v],X[u]),d,"g")
        if not np.isfinite(F).all(): raise RuntimeError("Nonfinite derivative.")
        return F.ravel()
    return rhs

def metrics(X,pairs):
    p=np.array([np.linalg.norm(X[u-1]-X[v-1]) for u,v in pairs],dtype=float)
    # Use all unordered pairs, not merely the monitored edges, to detect global disagreement.
    diameter=float(np.max(pdist(X))) if len(X)>1 else 0.0
    rms=float(np.sqrt(np.mean(np.sum((X-X.mean(axis=0))**2,axis=1))))
    return p,diameter,rms

def validate_settings(s,n,d):
    if s.architecture not in ("diffusive","linear"): raise ValueError("architecture must be diffusive or linear.")
    if s.mode not in ("time","tolerance"): raise ValueError("mode must be time or tolerance.")
    for key in ("sigma","end_time","tolerance","sample_dt","batch_duration","rtol","atol","state_limit","wall_seconds","plot_floor"):
        if not np.isfinite(getattr(s,key)) or getattr(s,key)<=0: raise ValueError(f"{key} must be finite and positive.")
    if not np.isfinite(s.hold_time) or s.hold_time<0: raise ValueError("hold_time must be finite and nonnegative.")
    if np.isnan(s.max_step) or s.max_step<=0: raise ValueError("max_step must be positive (or inf).")
    if s.solver not in ("DOP853","RK45","Radau","BDF","LSODA"): raise ValueError("Unsupported solver.")
    if any(not np.isfinite(t) or not 0<t<s.end_time for t in s.checkpoints): raise ValueError("Checkpoints must be strictly within the horizon.")
    # Estimate storage before allocating trajectory history.
    estimated=math.ceil(s.end_time/s.sample_dt)+math.ceil(s.end_time/s.batch_duration)+len(s.checkpoints)+2
    if estimated>s.max_samples or estimated*n*d>30_000_000:
        raise ValueError("Too many saved state values; increase sample_dt/batch_duration or reduce horizon.")
    if s.rtol<100*np.finfo(float).eps: raise ValueError("rtol too small for SciPy float64 integration.")

def simulate(G,X0,f,H,g,pairs,s,metadata=None,checkpoint_callback=None,progress=False,deadline=None):
    X0=np.asarray(X0,dtype=float); n=len(G)
    if X0.ndim!=2 or X0.shape[0]!=n or X0.shape[1]<1 or not np.isfinite(X0).all():
        raise ValueError("X0 must be a finite n-by-d matrix.")
    d=X0.shape[1]; validate_settings(s,n,d)
    if (H is None)==(g is None): raise ValueError("Supply exactly one of H or g.")
    if s.architecture=="linear" and g is not None: raise ValueError("Custom pairwise coupling requires diffusive architecture.")
    pairs=list(pairs)
    if any(u not in G or v not in G or u==v for u,v in pairs): raise ValueError("Invalid monitoring pair.")
    if np.max(np.abs(X0))>s.state_limit: raise ValueError("Initial state exceeds state_limit.")
    # Check output shapes and sampled pairwise diffusivity before integration.
    for x in X0:
        checked_vector(f(0.,x),d,"dynamics")
        if H is not None: checked_vector(H(x),d,"H")
        elif not np.allclose(checked_vector(g(x,x),d,"g(x,x)"),0.,rtol=0.,atol=1e-13):
            raise ValueError("Custom pairwise g(x,x) is nonzero at a tested initial state.")
    deadline=time.monotonic()+s.wall_seconds if deadline is None else deadline
    # Use a mutable deadline so time spent at checkpoints does not count against integration.
    deadline_box=[deadline]
    rhs=make_rhs(G,d,f,H,g,s.sigma,lambda:deadline_box[0],s.state_limit,architecture=s.architecture)
    # Keep the actual initial state and its diagnostics, including zero errors.
    ts=[0.]; xs=[X0.copy()]; p,e,r=metrics(X0,pairs); ps=[p]; es=[e]; rs=[r]
    status="running"; below_since=0. if e<=s.tolerance else None
    checkpoints=sorted(set(s.checkpoints)); grid_index=1
    t=0.; next_cp=0; last_report=0.
    def snapshot(label):
        return Result(np.array(ts),np.array(xs),pairs,np.array(ps),np.array(es),np.array(rs),label,s,G.copy(),dict(metadata or {}))
    if s.mode=="tolerance" and below_since is not None and s.hold_time==0:
        return snapshot("tolerance_reached")
    try:
        while t<s.end_time:
            cp=checkpoints[next_cp] if next_cp<len(checkpoints) else s.end_time
            stop=min(t+s.batch_duration,cp,s.end_time)
            if stop<=t: raise RuntimeError("Time increment below floating-point resolution.")
            # Global uniform grid plus exact segment boundary; never duplicate timestamps.
            sample=[]
            eps=8*np.finfo(float).eps*max(1.,abs(stop))
            while grid_index*s.sample_dt < stop-eps:
                q=grid_index*s.sample_dt; grid_index+=1
                if q>t: sample.append(q)
            while grid_index*s.sample_dt<=stop+eps: grid_index+=1
            sample.append(stop)
            # Integrate only to the next batch/checkpoint boundary; restart from the latest saved state.
            sol=solve_ivp(rhs,(t,stop),xs[-1].ravel(),method=s.solver,
                          t_eval=np.array(sample),rtol=s.rtol,atol=s.atol,max_step=s.max_step)
            if not sol.success or len(sol.t)!=len(sample):
                raise RuntimeError(f"Integration failed: {sol.message}")
            for q,y in zip(sol.t,sol.y.T):
                X=y.reshape(n,d)
                if not np.isfinite(X).all() or np.max(np.abs(X))>s.state_limit:
                    raise RuntimeError("Invalid saved state.")
                p,e,r=metrics(X,pairs)
                ts.append(float(q)); xs.append(X.copy()); ps.append(p); es.append(e); rs.append(r)
                # Dwell is evaluated at saved samples, not certified over continuous time.
                if s.mode=="tolerance":
                    if e<=s.tolerance:
                        if below_since is None: below_since=float(q)
                        if q-below_since>=s.hold_time-8*np.finfo(float).eps*max(1.,abs(q)):
                            return snapshot("tolerance_reached")
                    else: below_since=None
            t=stop
            if progress and (t-last_report>=max(s.end_time/10,s.batch_duration) or t==s.end_time):
                print(f"t={t:.6g}/{s.end_time:g}, diameter={es[-1]:.3e}",flush=True); last_report=t
            if next_cp<len(checkpoints) and t==cp:
                next_cp+=1
                if checkpoint_callback is not None:
                    pause_started=time.monotonic()
                    keep_going=checkpoint_callback(snapshot("checkpoint"))
                    deadline_box[0]+=time.monotonic()-pause_started
                    # Return the accumulated history unchanged when the user quits.
                    if not keep_going: return snapshot("user_stopped")
        status="end_time_reached" if s.mode=="time" else "safety_horizon_reached_without_tolerance"
    except KeyboardInterrupt:
        status="interrupted"; print("Interrupted; returning last saved sample.")
    except Exception as exc:
        status="failed"; print(f"Integration stopped: {type(exc).__name__}: {exc}")
        metadata=dict(metadata or {}); metadata["failure"]=f"{type(exc).__name__}: {exc}"
    return snapshot(status)

def plot_result(res,show=True):
    fig,(ax,bx)=plt.subplots(2,1,figsize=(10,7),sharex=True,layout="constrained")
    # Apply a floor only for log-axis rendering; never alter stored distances.
    floor=res.settings.plot_floor; t=res.times
    styles=["-","--","-.",":"]
    cmap=plt.get_cmap("tab10")
    # Cycle through colors and line styles for readable overlapping curves.
    for k,(u,v) in enumerate(res.pairs):
        ax.plot(t,np.maximum(res.pair_distances[:,k],floor),color=cmap(k%10),
                linestyle=styles[(k//10)%4],lw=2,alpha=1,label=f"{u} → {v}")
    if not res.pairs: ax.text(.5,.5,"No selected pairs",transform=ax.transAxes,ha="center")
    elif len(res.pairs)<=25: ax.legend(loc="center left",bbox_to_anchor=(1.01,.5),fontsize=9,framealpha=1)
    else: ax.text(.99,.98,f"{len(res.pairs)} curves; legend suppressed",transform=ax.transAxes,ha="right",va="top")
    ax.set_ylabel("Pair distance"); ax.set_yscale("log"); ax.set_title("Selected trajectory distances")
    bx.plot(t,np.maximum(res.diameter,floor),color="#111111",lw=2.5,label="Maximum pairwise distance")
    bx.plot(t,np.maximum(res.rms,floor),color="#1765a5",lw=2,ls="--",label="RMS disagreement")
    if res.settings.mode=="tolerance": bx.axhline(max(res.settings.tolerance,floor),color="#a52a2a",ls=":",lw=1.8,label="Tolerance")
    bx.set_yscale("log"); bx.set_xlabel("Time"); bx.set_ylabel("Global error"); bx.legend(loc="best",framealpha=1)
    for a in (ax,bx):
        a.grid(True,which="major",color="0.85"); a.tick_params(labelsize=10)
        for cp in res.settings.checkpoints:
            if cp<=res.final_time: a.axvline(cp,color="0.55",lw=.8,ls=":")
    fig.suptitle(f"Synchronization diagnostics | {res.status.replace('_',' ')} | t={res.final_time:.6g}",fontsize=13)
    if show: display(fig); plt.close(fig)
    return fig

def report_result(res):
    print(f"Architecture: {res.settings.architecture} | Status: {res.status} | final saved time: {res.final_time:.16g}")
    print(f"Final diameter: {res.diameter[-1]:.16e}; RMS: {res.rms[-1]:.16e}")
    if res.pairs: print(f"Largest final selected distance: {np.max(res.pair_distances[-1]):.16e}")
    # Check whether the error stayed small near the end, rather than just at the last sample.
    mask=res.times>=.9*res.final_time
    print(f"Largest sampled diameter over last tenth: {np.max(res.diameter[mask]):.16e}")
    print("Final state vectors (one row per vertex):")
    for v,x in enumerate(res.final_states,1): print(f"  {v}: {np.array2string(x,precision=16,max_line_width=120)}")
    if res.status=="tolerance_reached": print("Sampled tolerance/dwell condition met; not a proof of asymptotic synchronization.")
    if res.status=="failed": print("Incomplete run; do not infer successful integration or synchronization.")
    return res.final_states

def ask(label,default=None,parse=str,valid=lambda x:True):
    while True:
        # An empty response selects the displayed default; malformed values are requested again.
        raw=input(f"{label}"+(f" [{default}]" if default is not None else "")+": ").strip()
        try:
            x=parse(str(default) if raw=="" and default is not None else raw)
            if not valid(x): raise ValueError("Value outside allowed range.")
            return x
        except (ValueError,TypeError) as e: print(f"Invalid input: {e}")

def yes(label,default="n"):
    return ask(label+" (y/n)",default,lambda x:x.lower(),lambda x:x in ("y","n"))=="y"

def choice(label,options,default):
    return ask(label+" ("+" / ".join(options)+")",default,lambda x:x.lower(),lambda x:x in options)

def numbers(s):
    return np.array([float(a) for a in s.replace(","," ").split()],dtype=float)

def matrix(s):
    return np.array([numbers(row) for row in s.split(";") if row.strip()],dtype=float)

def vector_input(label,default,d,nonnegative=False,allow_scalar=False):
    def parse(x):
        a=numbers(x)
        if allow_scalar and a.size==1: a=np.repeat(a,d)
        if a.shape!=(d,) or not np.isfinite(a).all() or (nonnegative and np.any(a<0)):
            raise ValueError(f"Expected {d} finite values"+(" (or one scalar)" if allow_scalar else ""))
        return a
    return ask(label,default,parse)

def read_edge_file(path):
    # Allow an optional conventional CSV header; otherwise every row is an arc.
    with open(path,newline="",encoding="utf-8-sig") as f: rows=[r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    if rows and tuple(c.strip().lower() for c in rows[0]) in (("u","v","w"),("source","target","weight")):
        rows=rows[1:]
    return [tuple(map(float,r)) for r in rows]

def read_state_file(path,n,d):
    # Accept plain n-by-d CSV or this notebook's own exported vertex,x1,... header.
    with open(path,encoding="utf-8-sig") as f: first=f.readline().strip().split(",")
    if first[0].strip().lower()=="vertex":
        a=np.loadtxt(path,delimiter=",",skiprows=1,ndmin=2)
        if a.shape!=(n,d+1) or not np.array_equal(a[:,0],np.arange(1,n+1)):
            raise ValueError("Exported state CSV must contain vertex IDs 1..n in order.")
        return a[:,1:]
    return np.loadtxt(path,delimiter=",",ndmin=2)

def input_graph():
    while True:
        typ=choice("Graph input",["preset","edges","matrix","edge-csv","matrix-csv"],"preset")
        try:
            if typ=="preset":
                key=choice("Reference example",list(PRESETS),"arborescence")
                return make_graph(10,PRESETS[key]),key
            if typ in ("edges","edge-csv"):
                n=ask("Number of vertices",10,int,lambda x:x>=1)
                if typ=="edges":
                    raw=input("Arcs u,v,w separated by semicolons (empty = no arcs): ")
                    edges=[tuple(numbers(r)) for r in raw.split(";") if r.strip()]
                else: edges=read_edge_file(input("Edge CSV path: ").strip())
                return make_graph(n,edges),"user graph"
            A=matrix(input("Adjacency matrix (receiver rows; sender columns): ")) if typ=="matrix" else np.loadtxt(input("Matrix CSV path: ").strip(),delimiter=",",ndmin=2)
            return graph_from_matrix(A),"user graph"
        except (ValueError,OSError,TypeError) as exc: print(f"Invalid graph: {exc}. Please re-enter graph.")

def input_pairs(G,info):
    m=choice("Monitoring pairs",["tree","all-arcs","custom"],"tree")
    if m=="tree": return info["pairs"],info["kind"]
    if m=="all-arcs": return sorted(G.edges),"all arcs"
    def parse(raw):
        p=[]
        for row in raw.split(";"):
            if not row.strip(): continue
            u,v=map(int,row.replace(","," ").split())
            if u not in G or v not in G or u==v: raise ValueError("Invalid pair.")
            if (u,v) not in p: p.append((u,v))
        return p
    return ask("Pairs u,v separated by semicolons",None,parse),"custom pairs"

def show_source(fn):
    try: print(inspect.getsource(fn))
    except (OSError,TypeError): print(f"Source not available via inspect; see the definition cell for {fn.__name__}.")

def checkpoint_ui(res):
    print(f"Checkpoint t={res.final_time:g}; diameter={res.diameter[-1]:.6e}")
    plot_result(res)
    return yes("Continue to next checkpoint / stopping condition?","y")

def interactive_run():
    # Validate graph structure before collecting model and simulation settings.
    G,graph_name=input_graph(); n=len(G); d=int(DIM)
    info=analyze_graph(G)
    print(f"Vertices={n}; arcs={G.number_of_edges()}; weak components={info['weak_components']}")
    print(f"SCCs={info['sccs']}; root SCCs={info['root_sccs']}")
    if not info["rooted"]:
        print("WARNING / GRAPH REQUIREMENT FAILED: multiple root SCCs; no spanning out-arborescence exists.")
        print("Default monitoring will use a weak spanning forest; global diameter still includes every node.")
        if not yes("Override and proceed despite this warning?","n"):
            print("Cancelled before integration."); return None
    else:
        print(f"Unique root SCC; a spanning out-arborescence exists (default root {info['root']}).")
        if len(info['root_sccs'][0])>1:
            root=ask("Choose arborescence root",info['root'],int,lambda x:x in info['root_sccs'][0])
            info=analyze_graph(G,root)
    pairs,pair_kind=input_pairs(G,info)
    print("Model:",MODEL_NAME,"dimension:",d,"parameters:",PARAMS)
    architecture=choice("Coupling architecture",["diffusive","linear"],"diffusive")
    print("Architecture: " + ("diffusive: sum w*(H(sender)-H(receiver))" if architecture=="diffusive" else "linear/adjacency-based: sum w*H(sender)"))
    if architecture=="linear":
        degrees=np.asarray(adjacency(G).sum(axis=1)).ravel()
        print("Weighted indegrees:",degrees)
        if not np.all(degrees==degrees[0]):
            print("WARNING: unequal weighted indegrees; the equal-state manifold is generally not invariant unless H vanishes along the synchronized trajectory.")
            if not yes("Proceed with adjacency-based coupling despite this warning?","n"):
                print("Cancelled before integration."); return None
        else: print("Equal weighted indegrees: equal-state manifold is invariant, but attraction is not guaranteed.")
    options=["identity","first","tanh","matrix-output","custom-output"]
    if architecture=="diffusive": options.append("custom-pairwise")
    kind=choice("Coupling function H (independent of architecture)",options,"first")
    B=None
    if kind=="matrix-output":
        def parse_B(raw):
            a=matrix(raw)
            if a.shape!=(d,d) or not np.isfinite(a).all(): raise ValueError(f"Expected finite {d} x {d} matrix.")
            return a
        B=ask("Linear B matrix; semicolon-separated rows", ";".join(",".join(map(str,row)) for row in np.eye(d)),parse_B)
    H,g=coupling_functions(kind,d,B,custom_output,custom_pairwise)
    pos=lambda x:np.isfinite(x) and x>0
    nonneg=lambda x:np.isfinite(x) and x>=0
    sigma=ask("Global coupling strength sigma",1.,float,pos)
    init=choice("Initial conditions",["gaussian","uniform","manual","csv"],"gaussian")
    burn=0.; center=None; spread=None; seed=None; perturb=None; X0=None
    if init in ("gaussian","uniform"):
        center=vector_input("Common initial center",",".join(map(str,DEFAULT_CENTER)),d)
        burn=ask("Isolated model burn-in duration (0 = none)",DEFAULT_BURN_IN,float,nonneg)
        spread=vector_input("Gaussian std dev" if init=="gaussian" else "Uniform half-width","0.01",d,True,True)
        seed=ask("Random seed",20261207,int,lambda x:x>=0)
        # A local seeded generator makes the initial perturbations reproducible.
        rng=np.random.default_rng(seed)
        perturb=(rng.normal(size=(n,d)) if init=="gaussian" else rng.uniform(-1,1,size=(n,d)))*spread
        if burn==0: X0=center+perturb
    else:
        while True:
            try:
                X0=matrix(input("Initial states, rows separated by semicolons: ")) if init=="manual" else read_state_file(input("Initial-state CSV path: ").strip(),n,d)
                if X0.shape!=(n,d) or not np.isfinite(X0).all(): raise ValueError(f"Expected finite {n} x {d} array.")
                break
            except (ValueError,OSError) as exc: print(exc)
    mode=choice("Stop by",["time","tolerance"],"time")
    end=ask("End time" if mode=="time" else "Maximum time safety horizon",200.,float,pos)
    tol=ask("Maximum pairwise distance tolerance",1e-10,float,pos) if mode=="tolerance" else 1e-10
    hold=ask("Duration below tolerance (sampled)",5.,float,nonneg) if mode=="tolerance" else 0.
    dt=ask("Monitoring/sample interval",.05,float,pos)
    def cp_parse(raw):
        vals=sorted(set(numbers(raw)))
        if any(not np.isfinite(x) or not 0<x<end for x in vals): raise ValueError("Checkpoints must lie strictly within (0,end_time).")
        return tuple(float(x) for x in vals)
    cps=ask("Checkpoint times, comma-separated (empty = none)","",cp_parse)
    s=Settings(architecture=architecture,sigma=sigma,mode=mode,end_time=end,tolerance=tol,hold_time=hold,sample_dt=dt,checkpoints=cps)
    if yes("Customize solver / safety settings?","n"):
        s.solver=choice("Solver",["DOP853".lower(),"rk45","radau","bdf","lsoda"],"dop853")
        s.solver={"dop853":"DOP853","rk45":"RK45","radau":"Radau","bdf":"BDF","lsoda":"LSODA"}[s.solver]
        s.rtol=ask("Relative tolerance",s.rtol,float,pos); s.atol=ask("Absolute tolerance",s.atol,float,pos)
        s.max_step=ask("Maximum internal step (inf = unrestricted)","inf",float,lambda x:not np.isnan(x) and x>0)
        s.batch_duration=ask("Integration batch duration",s.batch_duration,float,pos)
        s.wall_seconds=ask("Total integration wall-time guard (seconds)",s.wall_seconds,float,pos)
        s.state_limit=ask("State magnitude limit",s.state_limit,float,pos)
        s.plot_floor=ask("Log plot display floor",s.plot_floor,float,pos)
    validate_settings(s,n,d)
    meta=dict(model=MODEL_NAME,dimension=d,model_parameters=dict(PARAMS),graph_name=graph_name,
              graph_analysis=info,monitoring=pair_kind,coupling_architecture=architecture,coupling=kind,B=None if B is None else B.tolist(),
              custom_parameters=dict(CUSTOM_COUPLING_PARAMS) if kind.startswith("custom") else {},
              init=init,seed=seed,center=None if center is None else center.tolist(),
              spread=None if spread is None else spread.tolist(),burn_in=burn)
    return review_and_run(G, pairs, H, g, s, meta, X0, center, perturb, burn)

def review_and_run(G, pairs, H, g, s, meta, X0, center, perturb, burn):
    # This single execution path is shared by the form and terminal interfaces.
    n, d = len(G), int(DIM)
    architecture, kind, init, mode = s.architecture, meta['coupling'], meta['init'], s.mode
    tol, spread = s.tolerance, meta['spread']
    validate_settings(s, n, d)
    # Display the full plan before any isolated or coupled integration takes place.
    print("\n========== REVIEW BEFORE INTEGRATION ==========")
    print(json.dumps(meta,indent=2,default=str)); print("Settings:",asdict(s))
    print("All weighted arcs (sender, receiver, weight):",list(G.edges(data="weight")))
    print("Monitored pairs:",pairs)
    print("Dynamics definition:"); show_source(dynamics)
    if kind=="custom-output": show_source(custom_output)
    if kind=="custom-pairwise": show_source(custom_pairwise)
    if X0 is not None: print("Initial states:\n",X0)
    else: print("Requested center before burn-in:",center,"\nGenerated perturbations:\n",perturb)
    if n<=100:
        M=laplacian(G) if architecture=="diffusive" else adjacency(G)
        print(("Weighted indegree Laplacian" if architecture=="diffusive" else "Weighted adjacency matrix")+" eigenvalues (floating-point; NOT a certificate):")
        print(np.linalg.eigvals(M.toarray()))
    else: print("Eigenvalue calculation skipped for n > 100.")
    if n<=100:
        ax=graph_plot(G,pairs); display(ax.figure); plt.close(ax.figure)
    if mode=="tolerance" and tol<10*s.atol:
        print("WARNING: target tolerance is close to or smaller than the solver absolute tolerance.")
    if init in ("gaussian","uniform") and not np.any(spread): print("WARNING: zero spread cannot test attraction from perturbed states.")
    if not yes("Start simulation with these settings?","n"):
        print("Cancelled before integration."); return None
    # Start the wall-time budget only after the user approves the plan.
    deadline=time.monotonic()+s.wall_seconds
    if burn>0:
        print("Preparing isolated-model center...",flush=True)
        def single(t,x):
            if time.monotonic()>deadline: raise RuntimeError("Burn-in wall-time limit reached.")
            if not np.isfinite(x).all() or np.max(np.abs(x))>s.state_limit: raise RuntimeError("Burn-in state safety limit exceeded.")
            return checked_vector(dynamics(t,x),d,"dynamics")
        try:
            # Burn-in uses negative model time so the coupled simulation always begins at t=0.
            sol=solve_ivp(single,(-burn,0.),center,method=s.solver,rtol=s.rtol,atol=s.atol,max_step=s.max_step,t_eval=[0.])
            if not sol.success or len(sol.t)!=1 or not np.isfinite(sol.y).all(): raise RuntimeError(sol.message)
            X0=sol.y[:,-1]+perturb
            meta["prepared_center"]=sol.y[:,-1].tolist()
            print("Prepared center:",sol.y[:,-1],"\nActual initial states:\n",X0)
            pause_started=time.monotonic()
            if not yes("Start coupled-network integration with these prepared states?","n"):
                print("Cancelled after burn-in; no network integration."); return None
            # Exclude time spent waiting for confirmation from the integration budget.
            deadline+=time.monotonic()-pause_started
        except Exception as exc:
            print(f"Burn-in failed: {exc}"); return None
    print("Integrating network...",flush=True)
    res=simulate(G,X0,dynamics,H,g,pairs,s,meta,checkpoint_ui,True,deadline)
    plot_result(res); report_result(res)
    return res

def save_result(res,directory):
    path=Path(directory); path.mkdir(parents=True,exist_ok=True)
    fig=plot_result(res,show=False)
    for ext in ("png","svg","eps"):
        try: fig.savefig(path/f"synchronization.{ext}",dpi=300,bbox_inches="tight")
        except Exception as exc: print(f"{ext} export failed: {exc}")
    plt.close(fig)
    # Save every sample as a compressed array archive; CSV files are easier for other tools to read.
    np.savez_compressed(path/"trajectories.npz",times=res.times,states=res.states,
                        pairs=np.array(res.pairs,dtype=int).reshape(-1,2),pair_distances=res.pair_distances,
                        diameter=res.diameter,rms=res.rms)
    for name,X in (("initial_states",res.states[0]),("final_states",res.final_states)):
        np.savetxt(path/f"{name}.csv",np.column_stack((np.arange(1,len(X)+1),X)),delimiter=",",
                   header="vertex,"+",".join(f"x{k+1}" for k in range(X.shape[1])),comments="",fmt=["%d"]+["%.17g"]*X.shape[1])
    with (path/"edges.csv").open("w",newline="") as f:
        writer=csv.writer(f); writer.writerow(["u","v","w"]); writer.writerows(res.graph.edges(data="weight"))
    np.savetxt(path/"errors.csv",np.column_stack((res.times,res.diameter,res.rms,res.pair_distances)),delimiter=",",
               header="time,diameter,rms"+"".join(f",pair_{u}_{v}" for u,v in res.pairs),comments="",fmt="%.17g")
    # Store numerical settings separately from model and graph metadata.
    settings=asdict(res.settings)
    if not np.isfinite(settings["max_step"]): settings["max_step"]="inf"
    (path/"run.json").write_text(json.dumps(dict(metadata=res.metadata,settings=settings,status=res.status,
                  final_time=res.final_time,final_diameter=float(res.diameter[-1])),indent=2,default=str,allow_nan=False))
    print("Saved to",path.resolve()); return path


def make_animation(res,max_frames=120,interval_ms=100):
    if max_frames<1 or interval_ms<=0: raise ValueError("Positive max_frames and interval required.")
    # Sample a bounded number of existing trajectory frames; no new ODE solve.
    ids=np.unique(np.linspace(0,len(res.times)-1,min(max_frames,len(res.times)),dtype=int))
    X=res.states[ids]; flat=X.reshape(-1,X.shape[-1]); centered=flat-flat.mean(axis=0)
    # Thin SVD yields a fixed orthonormal coordinate basis.
    _,_,Vt=np.linalg.svd(centered,full_matrices=False)
    q=centered@Vt[:min(3,len(Vt))].T
    rgb=np.zeros((len(flat),3)); rgb[:,:q.shape[1]]=q
    # One shared RGB scale across all frames avoids artificial color convergence.
    scale=np.max(np.abs(rgb)); rgb=.5+(.48/scale)*rgb if scale>0 else np.full_like(rgb,.5)
    rgb=rgb.reshape(len(ids),len(res.graph),3)
    G=res.graph; pos=nx.spring_layout(G,seed=19)
    fig,ax=plt.subplots(figsize=(7,5),layout="constrained")
    nx.draw_networkx_edges(G,pos,ax=ax,arrows=True,arrowsize=16,node_size=650,connectionstyle="arc3,rad=0.08")
    nodes=nx.draw_networkx_nodes(G,pos,ax=ax,nodelist=sorted(G),node_color=rgb[0],node_size=650,edgecolors="black")
    nx.draw_networkx_labels(G,pos,ax=ax,font_color="white",font_weight="bold")
    if G.number_of_edges()<=20:
        nx.draw_networkx_edge_labels(G,pos,edge_labels={e:f"{G.edges[e]['weight']:.5g}" for e in G.edges},ax=ax,font_size=8)
    ax.set_axis_off(); title=ax.set_title("")
    # Only node face colors and the numeric title change; the graph layout stays fixed.
    def update(k):
        nodes.set_facecolor(rgb[k]); i=ids[k]
        title.set_text(f"t = {res.times[i]:.5g} | diameter = {res.diameter[i]:.3e}")
        return nodes,title
    anim=FuncAnimation(fig,update,frames=len(ids),interval=interval_ms,blit=False,repeat=True)
    plt.close(fig)
    return anim


if __name__ == '__main__':
    result = interactive_run()
    final_states = None if result is None else result.final_states
    if result is not None and yes('Export figures and data?', 'n'):
        directory = ask('Output directory', 'sync_output')
        if not Path(directory).exists() or yes(f'Overwrite matching files in {directory}?', 'n'):
            save_result(result, directory)
    if result is not None and yes('Save GIF animation?', 'n'):
        path = Path(ask('GIF path', 'network.gif'))
        if not path.exists() or yes(f'Overwrite {path}?', 'n'):
            path.parent.mkdir(parents=True, exist_ok=True)
            animation = make_animation(result)
            animation.save(path, writer=PillowWriter(fps=10))
            print('Saved', path)
