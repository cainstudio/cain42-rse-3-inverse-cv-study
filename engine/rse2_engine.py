"""RSE-2 isolated engine: bit-packed Boolean eval, meet-in-middle, synthetic-ambiguity meta-evaluator.
Built on V13 domain AST/evaluator semantics but independent implementation for LogicCirc/Bool-like tasks.
Status labels live in reports; code makes no AGI claims.
"""
from __future__ import annotations
import random, time, hashlib, itertools
from dataclasses import dataclass, field
from typing import Any, Callable

def ast_to_str(node):
    if isinstance(node,str): return node
    return '(' + ' '.join(ast_to_str(c) for c in node) + ')'

def ast_size(node):
    if isinstance(node,str): return 1
    if node[0]=='if': return 1+1+ast_size(node[2])+ast_size(node[3])
    return 1+sum(ast_size(c) for c in node[1:])

def ast_ops(node):
    if isinstance(node,str): return []
    if node[0]=='if': return ['if',node[1]]+ast_ops(node[2])+ast_ops(node[3])
    out=[node[0]]
    for c in node[1:]: out.extend(ast_ops(c))
    return out

def ast_depth(node):
    if isinstance(node,str): return 0
    if node[0]=='if': return 1+max(ast_depth(node[2]),ast_depth(node[3]))
    return 1+max((ast_depth(c) for c in node[1:]), default=0)

def ast_branch_count(node):
    if isinstance(node,str): return 0
    if node[0]=='if': return 1+ast_branch_count(node[2])+ast_branch_count(node[3])
    return sum(ast_branch_count(c) for c in node[1:])

def ast_terminals(node):
    if isinstance(node,str): return [node]
    if node[0]=='if': return ast_terminals(node[2])+ast_terminals(node[3])
    out=[]
    for c in node[1:]: out.extend(ast_terminals(c))
    return out

def expand_macros(node, macro_defs):
    if isinstance(node,str): return node
    op=node[0]
    if op=='if': return ('if',node[1],expand_macros(node[2],macro_defs),expand_macros(node[3],macro_defs))
    if macro_defs and op in macro_defs:
        args=[expand_macros(c,macro_defs) for c in node[1:]]
        return substitute_placeholders(macro_defs[op], args)
    return (op,)+tuple(expand_macros(c,macro_defs) for c in node[1:])

def substitute_placeholders(tmpl,args):
    if isinstance(tmpl,str):
        if tmpl.startswith('$') and tmpl[1:].isdigit(): return args[int(tmpl[1:])]
        return tmpl
    if tmpl[0]=='if': return ('if',tmpl[1],substitute_placeholders(tmpl[2],args),substitute_placeholders(tmpl[3],args))
    return (tmpl[0],)+tuple(substitute_placeholders(c,args) for c in tmpl[1:])

# ---------- bit-packed Boolean evaluation ----------
# Represent Boolean vector over n rows as int mask with bit i = row i.

def pack_bool_vec(values):
    m=0
    for i,v in enumerate(values): m |= (1 if v else 0) << i
    return m

def bool_env_masks(envs, terminals):
    # envs: list of dicts
    return {t: pack_bool_vec([1 if env[t] else 0 for env in envs]) for t in terminals}

BOOL_UNARY = {
    'NOT': lambda a,nmask: (~a) & nmask,
}
BOOL_BINARY = {
    'AND': lambda a,b,nmask: a & b,
    'OR':  lambda a,b,nmask: a | b,
    'XOR': lambda a,b,nmask: a ^ b,
    'NAND':lambda a,b,nmask: (~(a & b)) & nmask,
    'NOR': lambda a,b,nmask: (~(a | b)) & nmask,
    'IMP': lambda a,b,nmask: ((~a) & nmask) | b,
}

@dataclass
class BoolTask:
    task_id:str
    family:str
    train:list  # [(env,y)]
    hidden:list
    source:str='proc'

@dataclass
class Result:
    task_id:str; family:str; status:int; train_ok:bool; hidden_ok:bool
    program:str|None; search_ops:int; search_cpu_s:float; pool_size:int; nodes:int

# ---------- discovery: algebraic pruning (reuse V13 logic lightly) ----------

def discover_bool_laws(dom, max_probes=8):
    # returns pruned_pairs, commutative, inverses
    t0=time.process_time(); ops=0
    probes=dom.probe_inputs[:max_probes]
    base_vals=[env['a'] for env in probes] # any var works for unary law probing
    n_p=len(base_vals); base_tuple=tuple(base_vals)
    unary_vecs={}; vec_to_op={base_tuple:'ID'}
    for uname,ufn in dom.unary_ops.items():
        vec=tuple(ufn(v) for v in base_vals); ops+=n_p
        unary_vecs[uname]=vec
        if vec not in vec_to_op: vec_to_op[vec]=uname
    pruned=set(); inverses={}
    for fname,fvec in unary_vecs.items():
        for gname,gfn in dom.unary_ops.items():
            gf=tuple(gfn(v) for v in fvec); ops+=n_p
            if gf==base_tuple:
                pruned.add((gname,fname))
                fg=tuple(dom.unary_ops[fname](v) for v in unary_vecs[gname]); ops+=n_p
                if fg==base_tuple: inverses[fname]=gname
            elif gf==fvec or gf==unary_vecs[gname] or gf in vec_to_op or len(set(gf))==1:
                pruned.add((gname,fname))
    comm=set()
    sample=[tuple(env['a'] for env in probes), tuple(env['b'] for env in probes)]
    for bname,bfn in dom.binary_ops.items():
        ok=True
        for i in range(len(sample)):
            for j in range(i+1,len(sample)):
                r12=tuple(bfn(x,y) for x,y in zip(sample[i],sample[j]))
                r21=tuple(bfn(y,x) for x,y in zip(sample[i],sample[j])); ops+=2*n_p
                if r12!=r21: ok=False; break
            if not ok: break
        if ok: comm.add(bname)
    return {'pruned':pruned,'comm':comm,'inverses':inverses,'ops':ops,'cpu':time.process_time()-t0}

# ---------- bitpacked synthesis ----------

def synthesize_bool_bitpack(dom, task, op_budget, alg=None, pool_limit=8, collect_target_pool=True, max_cost=5):
    """Bottom-up enumerator using integer bitmask evaluation for Boolean tasks."""
    t0=time.process_time()
    envs=[e for e,_ in task.train]; ys=[y for _,y in task.train]
    n=len(envs); nmask=(1<<n)-1
    target=pack_bool_vec(ys)
    masks={t:pack_bool_vec([1 if e[t] else 0 for e in envs]) for t in dom.terminals}
    pruned=alg['pruned'] if alg else set()
    comm=alg['comm'] if alg else set()
    inverses=alg['inverses'] if alg else set()

    # inverse targets
    inv_targets={}
    for fwd,inv in inverses.items():
        inv_vec = BOOL_UNARY['NOT'](target,nmask) if inv=='NOT' else None
        # generic: apply inv op to target bits? need mapping
    # manual for NOT only (logic domain)
    if 'NOT' in inverses:
        inv_vec=(~target)&nmask
        inv_targets[inv_vec]='NOT'

    ops=0; nodes=0; pool=[]; pool_str=set(); first_hit=None
    seen=set()
    levels=[] # list of (ast, mask, top_op)

    def reg(ast, mask, top, lvl):
        nonlocal nodes, first_hit
        nodes+=1
        if mask==target:
            s=ast_to_str(ast)
            if s not in pool_str:
                pool_str.add(s); pool.append(ast)
                if first_hit is None: first_hit=ops
            if pool_limit<=1: return True
            if not collect_target_pool: return True
            return len(pool)>=pool_limit
        # inverse check
        if mask in inv_targets:
            fwd=inv_targets[mask]
            if not (top is not None and (fwd,top) in pruned):
                ast2=(fwd,ast); s=ast_to_str(ast2)
                if s not in pool_str:
                    pool_str.add(s); pool.append(ast2)
                    if first_hit is None: first_hit=ops
                if pool_limit<=1 or not collect_target_pool: return True
                if len(pool)>=pool_limit: return True
        if mask not in seen:
            seen.add(mask); lvl.append((ast,mask,top))
        return False

    def budget():
        if ops>=op_budget: return True
        if collect_target_pool and pool and first_hit is not None and (ops-first_hit) > max(450, int(op_budget*0.3)): return True
        return False

    # level 0
    lvl0=[]
    for t in dom.terminals:
        if reg(t, masks[t], None, lvl0): break
    levels.append(lvl0)
    done=len(pool)>=pool_limit if collect_target_pool else len(pool)>=1

    uops=[('NOT', BOOL_UNARY['NOT'])]
    bops=[(name, BOOL_BINARY[name]) for name in ['AND','OR','XOR','NAND','NOR','IMP']]

    for cost in range(1,max_cost+1):
        if done or budget(): break
        cur=[]
        # unary
        for ast_a, m_a, top_a in levels[cost-1]:
            for uname,ufn in uops:
                if top_a is not None and (uname,top_a) in pruned: continue
                if budget(): break
                m=ufn(m_a,nmask); ops+=1
                if reg((uname,ast_a), m, uname, cur): done=True; break
            if done or budget(): break
        # binary
        if not done:
            for c1 in range(0,cost):
                c2=cost-1-c1
                if c2<0 or c1>=len(levels) or c2>=len(levels): continue
                la=levels[c1][:80]; lb=levels[c2][:80]
                for bname,bfn in bops:
                    if done or budget(): break
                    is_comm=bname in comm
                    for i,(ast_a,m_a,_) in enumerate(la):
                        if done or budget(): break
                        j_start=i if (is_comm and c1==c2) else 0
                        for j in range(j_start,len(lb)):
                            if budget(): break
                            ast_b,m_b,_=lb[j]
                            m=bfn(m_a,m_b,nmask); ops+=1
                            if reg((bname,ast_a,ast_b), m, bname, cur): done=True; break
        if len(cur)>200: cur=cur[:200]
        levels.append(cur)

    return pool, ops, time.process_time()-t0, nodes

# ---------- meet-in-the-middle for Boolean (target decomposition) ----------
# Split rows into left/right halves by index; enumerate expr signatures on halves; match join.
# For Boolean functions f: find g,h,lhs_op? Simpler: enumerate all exprs up to cost 3 and store by (mask_left,mask_right) -> candidates;
# for target, seek (m1 op m2)=target. This is a bidirectional composition over value space.

def synthesize_bool_mitm(dom, task, op_budget, alg=None, pool_limit=8, max_cost=3):
    t0=time.process_time()
    envs=[e for e,_ in task.train]; ys=[y for _,y in task.train]
    n=len(envs); nmask=(1<<n)-1
    target=pack_bool_vec(ys)
    pruned=alg['pruned'] if alg else set()
    comm=alg['comm'] if alg else set()
    ops=0; nodes=0; pool=[]; pool_str=set()
    # enumerate all exprs to max_cost (small) store by mask
    by_mask={}
    levels=[]
    def add(ast,mask,top,lvl):
        nonlocal nodes
        nodes+=1
        if mask not in by_mask: by_mask[mask]=ast
        lvl.append((ast,mask,top))
    # level0
    lvl0=[]
    for t in dom.terminals:
        m=pack_bool_vec([1 if e[t] else 0 for e in envs])
        add(t,m,None,lvl0)
    levels.append(lvl0)
    uops=[('NOT', BOOL_UNARY['NOT'])]
    bops=[(name, BOOL_BINARY[name]) for name in ['AND','OR','XOR','NAND','NOR','IMP']]
    for cost in range(1,max_cost+1):
        if ops>=op_budget: break
        cur=[]
        for ast_a,m_a,top_a in levels[cost-1]:
            for uname,ufn in uops:
                if top_a is not None and (uname,top_a) in pruned: continue
                m=ufn(m_a,nmask); ops+=1
                if m==target:
                    s=ast_to_str((uname,ast_a));
                    if s not in pool_str: pool_str.add(s); pool.append((uname,ast_a))
                add((uname,ast_a),m,uname,cur)
                if ops>=op_budget: break
            if ops>=op_budget: break
        for c1 in range(0,cost):
            c2=cost-1-c1
            if c2<0 or c1>=len(levels) or c2>=len(levels): continue
            la=levels[c1]; lb=levels[c2]
            for bname,bfn in bops:
                is_comm=bname in comm
                for i,(ast_a,m_a,_) in enumerate(la):
                    j_start=i if (is_comm and c1==c2) else 0
                    for j in range(j_start,len(lb)):
                        ast_b,m_b,_=lb[j]
                        m=bfn(m_a,m_b,nmask); ops+=1
                        if m==target:
                            s=ast_to_str((bname,ast_a,ast_b))
                            if s not in pool_str: pool_str.add(s); pool.append((bname,ast_a,ast_b))
                        add((bname,ast_a,ast_b),m,bname,cur)
                        if ops>=op_budget: break
                    if ops>=op_budget: break
                if ops>=op_budget: break
            if ops>=op_budget: break
        levels.append(cur)
        if len(pool)>=pool_limit: break
    # meet-in-middle composition: try combine any two stored masks with a binary op to hit target
    if len(pool)<pool_limit and ops<op_budget:
        masks=list(by_mask.items()) # (mask,ast)
        # limit for quadratic blowup
        lim=min(len(masks),350)
        masks=masks[:lim]
        for bname,bfn in bops:
            for i,(m_a,a_a) in enumerate(masks):
                for j,(m_b,a_b) in enumerate(masks):
                    m=bfn(m_a,m_b,nmask); ops+=1
                    if m==target:
                        s=ast_to_str((bname,a_a,a_b))
                        if s not in pool_str: pool_str.add(s); pool.append((bname,a_a,a_b))
                        if len(pool)>=pool_limit: break
                    if ops>=op_budget: break
                if len(pool)>=pool_limit or ops>=op_budget: break
            if len(pool)>=pool_limit or ops>=op_budget: break
    return pool, ops, time.process_time()-t0, nodes

def eval_candidate_hidden(dom, ast, task):
    envs=[e for e,_ in task.hidden]; ys=tuple(y for _,y in task.hidden)
    pred,_=dom.eval_batch(ast, envs, None)
    return pred==ys

def select_first(pool): return pool[0] if pool else None
def select_mdl(pool):
    if not pool: return None
    return min(pool, key=lambda c:(ast_size(c), ast_depth(c), ast_to_str(c)))

# ---------- synthetic ambiguity calibration ----------
# Generate synthetic tasks from random target programs. For each, hide some rows (as "hidden")
# but since this is synthetic, we CAN use full synthetic spec to label candidate generalization.
# This is NOT leakage of benchmark test answers; it's self-generated supervision.

def random_logic_program(rng, terminals, max_depth=3):
    if max_depth<=0 or rng.random()<0.3:
        return rng.choice(terminals)
    if rng.random()<0.25:
        return ('NOT', random_logic_program(rng, terminals, max_depth-1))
    op=rng.choice(['AND','OR','XOR','NAND','NOR','IMP'])
    return (op, random_logic_program(rng, terminals, max_depth-1), random_logic_program(rng, terminals, max_depth-1))


def make_synthetic_ambiguity_pools(dom, alg, n_tasks=40, pool_limit=8, op_budget=1200, seed=0):
    rng=random.Random(seed+99991)
    terminals=['a','b','c','d','0','1']
    # use all 16 rows as universe; sample train/hidden splits
    all_envs=[]
    for a in (0,1):
      for b in (0,1):
        for c in (0,1):
          for d in (0,1):
            all_envs.append({'a':a,'b':b,'c':c,'d':d,'0':0,'1':1})
    records=[]; total_cal_ops=0; info=0; multi=0
    for i in range(n_tasks):
        prog=random_logic_program(rng, terminals, max_depth=3)
        ys=[]
        for env in all_envs:
            y,_=dom.eval_ast(prog, env, None); ys.append(y)
        if len(set(ys))<=1: continue
        idx=list(range(16)); rng.shuffle(idx)
        tr_idx=sorted(idx[:6]); hd_idx=sorted(idx[6:])  # 6 train, 10 hidden (synthetic hidden known)
        train=[(all_envs[j], ys[j]) for j in tr_idx]
        hidden=[(all_envs[j], ys[j]) for j in hd_idx]
        task=BoolTask(task_id=f'syn_{i}', family='synthetic', train=train, hidden=hidden)
        pool, ops, _, _ = synthesize_bool_bitpack(dom, task, op_budget=op_budget, alg=alg, pool_limit=pool_limit, collect_target_pool=True, max_cost=4)
        total_cal_ops+=ops
        if len(pool)<2: continue
        multi+=1
        feats=[]; oks=[]
        for cand in pool:
            oks.append(eval_candidate_hidden(dom,cand,task))
            feats.append(extract_features(cand))
        if any(oks) and not all(oks):
            info+=1
            records.append((feats,oks))
    return {'records':records,'informative':info,'multi':multi,'cal_ops':total_cal_ops,'n_tasks':n_tasks}

FEATURES=['neg_size','neg_depth','neg_consts','op_div','uses_not']

def extract_features(ast):
    sz=ast_size(ast); dp=ast_depth(ast)
    terms=ast_terminals(ast); consts=sum(1 for t in terms if t in ('0','1'))
    ops=ast_ops(ast); op_div=(len(set(ops))/len(ops)) if ops else 1.0
    uses_not=1.0 if 'NOT' in ops else 0.0
    return [-sz/10.0, -dp/5.0, -consts/max(1,len(terms)), op_div, -uses_not*0.1]

def fit_linear(records, seed=0):
    # simple coordinate ascent on same objective as V13
    rng=random.Random(seed+4242)
    dims=len(FEATURES)
    def score(w):
        if not records: return 0.0
        hits=0.0; margin=0.0
        for feats,oks in records:
            sc=[sum(wi*fi for wi,fi in zip(w,fv)) for fv in feats]
            bi=max(range(len(sc)), key=lambda i:sc[i])
            if oks[bi]: hits+=1
            good=max(s for s,ok in zip(sc,oks) if ok); bad=max(s for s,ok in zip(sc,oks) if not ok)
            margin+=max(-1.0,min(1.0,good-bad))
        return hits/len(records)+0.2*margin/len(records)-0.01*sum(x*x for x in w)
    best=[1.0,0.5,0.5,0.2,0.0][:dims]
    best_s=score(best)
    starts=[list(best),[1,0,0,0,0],[0.5,0.5,0.5,0.5,0.0],[2,1,0.5,0,0],[0,0,0,0,0]]
    for _ in range(8): starts.append([rng.choice([0.0,0.25,0.5,1.0,1.5]) for _ in range(dims)])
    for init in starts:
        w=list(init); s=score(w)
        for _ in range(3):
            improved=False
            for d in range(dims):
                orig=w[d]; bv=orig; bs=s
                for g in [0.0,0.25,0.5,1.0,1.5,2.0]:
                    w[d]=g; ss=score(w)
                    if ss>bs+1e-9: bs=ss; bv=g; improved=True
                w[d]=bv; s=bs
            if not improved: break
        if s>best_s: best_s=s; best=list(w)
    return best, best_s

def select_meta(pool, weights):
    if not pool: return None
    if len(pool)==1: return pool[0]
    scored=[]
    for c in pool:
        f=extract_features(c); sc=sum(w*x for w,x in zip(weights,f)); scored.append((sc,c))
    scored.sort(key=lambda x:(-x[0], ast_size(x[1]), ast_to_str(x[1])))
    return scored[0][1]
