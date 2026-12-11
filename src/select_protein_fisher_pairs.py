"""Select the top-N Fisher-discriminative heavy-atom pair distances that separate
the BOUND (Pi ~3 A) from the UNBOUND (Pi >7 A) protein ensemble, and write the
md_protein_fisher_{pairs,targets,starts}.npy consumed by env_protein_multicv.py.

Two phases (run --generate first, then --select; or --all for both):

  --generate : push Pi outward with the validated 1-D env_protein.py hand policy,
               saving one full-frame snapshot per action (restricted to a pocket
               candidate-atom set) plus the Mg-P distance, to an .npz ensemble.
  --select   : classify frames as bound (Mg-P <= --bound-max) / unbound
               (Mg-P >= --unbound-min), build candidate pairs
               {(P,x),(Mg,x) : x in pocket}, score each by the Fisher discriminant
               J = (mu_unbound - mu_bound)^2 / (var_unbound + var_bound), keep the
               best pair per protein residue, take the top-N, and write the .npy
               triple + a report CSV.

Candidate pocket atoms = protein heavy atoms whose CA lies within --pocket-cutoff
Angstrom of the phosphate P in the bound structure. Physically, the distances
that change most on unbinding are phosphate/Mg -> pocket-residue distances, so
those form the candidate set.

Usage:
  PYTHONPATH=src python src/select_protein_fisher_pairs.py --all \
      --episodes 2 --propagation-steps 1500 --max-actions 40 --n-select 15
"""
import os, sys, argparse, csv, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import openmm.unit as unit
import openmm.app as omm_app

ENSEMBLE_NPZ = os.path.join(HERE, "protein_fisher_ensemble.npz")
PAIRS_NPY    = os.path.join(HERE, "md_protein_fisher_pairs.npy")
TARGETS_NPY  = os.path.join(HERE, "md_protein_fisher_targets.npy")
STARTS_NPY   = os.path.join(HERE, "md_protein_fisher_starts.npy")
REPORT_CSV   = os.path.join(HERE, "protein_fisher_selection_report.csv")

MG_INDEX = 7799
P_INDEX  = 7840


# --------------------------------------------------------------------------
# candidate pocket atoms (parsed from the bound PDB, no MD needed)
# --------------------------------------------------------------------------
def build_candidate_atoms(pdb_path, pocket_cutoff_A=12.0):
    pdb = omm_app.PDBFile(pdb_path)
    pos_A = np.asarray(pdb.getPositions(asNumpy=True).value_in_unit(unit.nanometer)) * 10.0
    atoms = list(pdb.topology.atoms())
    p_xyz = pos_A[P_INDEX]

    # protein heavy atoms (segid PROA/PROB via chain id P; element != H)
    prot_heavy = []
    ca_by_res = {}
    for i, a in enumerate(atoms):
        res = a.residue
        elem = (a.element.symbol if a.element is not None else a.name[0])
        if elem == "H":
            continue
        chain = res.chain.id
        if chain not in ("P",):          # protein chains carry chain id 'P' here
            continue
        prot_heavy.append(i)
        if a.name == "CA":
            ca_by_res[(chain, res.id)] = pos_A[i]

    # keep heavy atoms whose residue CA is within cutoff of P
    keep = []
    for i in prot_heavy:
        res = atoms[i].residue
        ca = ca_by_res.get((res.chain.id, res.id))
        if ca is None:
            continue
        if np.linalg.norm(ca - p_xyz) <= pocket_cutoff_A:
            keep.append(i)
    keep = sorted(set(keep))
    res_of = {i: f"{atoms[i].residue.name}{atoms[i].residue.id}:{atoms[i].name}" for i in keep}
    print(f"[cand] pocket protein heavy atoms within {pocket_cutoff_A} A of P: {len(keep)}")
    return keep, res_of, atoms


# --------------------------------------------------------------------------
# phase 1: generate ensemble
# --------------------------------------------------------------------------
def generate(args):
    from env_protein import ProteinEnv, MAX_ACTIONS_PER_EPISODE
    from hand_policy_protein import hand_action_norm

    keep, res_of, _ = build_candidate_atoms(
        os.path.join(HERE, "traj_0.restart.pdb"), args.pocket_cutoff)
    cand = np.array([MG_INDEX, P_INDEX] + keep, dtype=int)   # index 0=Mg, 1=P
    # patch env_protein module constants for a cheaper push BEFORE building the env
    import env_protein as EP
    EP.PROPAGATION_STEPS = args.propagation_steps
    EP.DCDFREQ = min(EP.DCDFREQ, args.propagation_steps)
    env = ProteinEnv(rng=np.random.default_rng(args.seed))
    frames_xyz, frames_mgp = [], []
    max_a = min(args.max_actions, MAX_ACTIONS_PER_EPISODE)
    t0 = time.time()
    for ep in range(args.episodes):
        env.reset()
        # record the minimized start frame
        pos_A = np.asarray(env.current_positions.value_in_unit(unit.nanometer)) * 10.0
        frames_xyz.append(pos_A[cand]); frames_mgp.append(env.current_cv1)
        for t in range(max_a):
            a = hand_action_norm(env.current_cv1)
            env.step(a)
            pos_A = np.asarray(env.current_positions.value_in_unit(unit.nanometer)) * 10.0
            frames_xyz.append(pos_A[cand]); frames_mgp.append(env.current_cv1)
            if t % 5 == 0 or t == max_a - 1:
                print(f"  ep{ep} act{t+1}/{max_a}  Mg-P={env.current_cv1:.2f} A  "
                      f"wall={time.time()-t0:.0f}s")
            if env.current_cv1 >= args.unbound_min + 1.0:
                break
    frames_xyz = np.asarray(frames_xyz, dtype=np.float32)   # (F, n_cand, 3)
    frames_mgp = np.asarray(frames_mgp, dtype=np.float32)   # (F,)
    np.savez_compressed(ENSEMBLE_NPZ, xyz=frames_xyz, mgp=frames_mgp,
                        cand_indices=cand,
                        cand_names=np.array([res_of.get(int(i), "LIG") for i in cand]))
    print(f"[gen] saved {frames_xyz.shape[0]} frames "
          f"(Mg-P range {frames_mgp.min():.2f}-{frames_mgp.max():.2f} A) to {ENSEMBLE_NPZ}")


# --------------------------------------------------------------------------
# phase 2: Fisher selection
# --------------------------------------------------------------------------
def fisher_select(args):
    d = np.load(ENSEMBLE_NPZ, allow_pickle=True)
    xyz  = d["xyz"]              # (F, n_cand, 3); local index 0=Mg, 1=P
    mgp  = d["mgp"]             # (F,)
    cand = d["cand_indices"]    # (n_cand,) global atom indices
    names = d["cand_names"]
    F, n_cand, _ = xyz.shape
    bound_mask   = mgp <= args.bound_max
    unbound_mask = mgp >= args.unbound_min
    print(f"[sel] frames={F}  bound(<= {args.bound_max})={bound_mask.sum()}  "
          f"unbound(>= {args.unbound_min})={unbound_mask.sum()}")
    if bound_mask.sum() < 3 or unbound_mask.sum() < 3:
        raise SystemExit("Not enough bound/unbound frames; run --generate with a "
                         "longer push (--max-actions / more --episodes) or relax "
                         "--bound-max / --unbound-min.")

    # candidate pairs: (Mg,x) and (P,x) for every pocket atom x (local idx>=2)
    anchors = [(0, "Mg"), (1, "P")]
    rows = []
    for li in range(2, n_cand):
        dvec = xyz[:, li, :]                       # (F,3)
        for (ai, aname) in anchors:
            av = xyz[:, ai, :]
            dist = np.linalg.norm(dvec - av, axis=1)   # (F,)
            db, du = dist[bound_mask], dist[unbound_mask]
            var = db.var() + du.var()
            J = (du.mean() - db.mean()) ** 2 / var if var > 1e-9 else 0.0
            rows.append({
                "anchor": aname, "anchor_index": int(cand[ai]),
                "atom_index": int(cand[li]), "atom_name": str(names[li]),
                "residue": str(names[li]).split(":")[0],
                "start_bound_A": float(db.mean()), "target_unbound_A": float(du.mean()),
                "delta_A": float(du.mean() - db.mean()), "fisher_J": float(J),
            })
    rows.sort(key=lambda r: r["fisher_J"], reverse=True)

    # keep best pair per residue for diversity, then take top-N
    seen_res, chosen = set(), []
    for r in rows:
        key = (r["anchor"], r["residue"])
        if key in seen_res:
            continue
        seen_res.add(key)
        chosen.append(r)
        if len(chosen) >= args.n_select:
            break

    pairs   = np.array([[r["anchor_index"], r["atom_index"]] for r in chosen], dtype=int)
    targets = np.array([r["target_unbound_A"] for r in chosen], dtype=float)
    starts  = np.array([r["start_bound_A"] for r in chosen], dtype=float)
    np.save(PAIRS_NPY, pairs); np.save(TARGETS_NPY, targets); np.save(STARTS_NPY, starts)
    with open(REPORT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(chosen)
    print(f"[sel] wrote {len(chosen)} Fisher pairs -> {PAIRS_NPY}")
    print(f"[sel] |delta|_sum = {np.sum(np.abs(targets - starts)):.2f} A  (initial collective-CV scale)")
    for r in chosen:
        print(f"    {r['anchor']}-{r['atom_name']:12s}  bound={r['start_bound_A']:5.2f} "
              f"-> unbound={r['target_unbound_A']:5.2f}  J={r['fisher_J']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--max-actions", type=int, default=40)
    ap.add_argument("--propagation-steps", type=int, default=1500,
                    help="informational; env_protein uses its module constant unless patched")
    ap.add_argument("--pocket-cutoff", type=float, default=12.0)
    ap.add_argument("--bound-max", type=float, default=4.5)
    ap.add_argument("--unbound-min", type=float, default=7.0)
    ap.add_argument("--n-select", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.all or args.generate:
        generate(args)
    if args.all or args.select:
        fisher_select(args)
    if not (args.all or args.generate or args.select):
        ap.error("pass --generate, --select, or --all")


if __name__ == "__main__":
    main()
