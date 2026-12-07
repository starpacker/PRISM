"""Execute named target/auxiliary programs on permitted two-ns prefixes only."""
import json
from pathlib import Path
import subprocess
import time
import tomllib
import mdtraj as md
import numpy as np
from prism.v2 import operators as ops
from scripts.v5_multisource_opportunity_screen import BASE,check_budget,digest,sealed_sources,source_allowed


def audit():
    check_budget();start,cpu=time.perf_counter(),time.process_time()
    configpath=Path('results/benchmark/atlas_t03_rotamer_v1/config.json');config=json.loads(configpath.read_text())
    coveragepath=BASE/'atlas_coverage_v1.json';partners={(r['system'],r['replica'],r['query']):r for r in json.loads(coveragepath.read_text())['static_nonlocal_partners']}
    canonpath=Path('data/splits/global_canonical.json');canon={r['system']:r for r in json.loads(canonpath.read_text())['systems'] if r['dataset']=='ATLAS'}
    sealed,accessions,sealed_hashes=sealed_sources();root=Path(tomllib.loads(Path('configs/local.toml').read_text())['paths']['atlas'])
    rows=[]
    for case in config['cases']:
        check_budget()
        if not source_allowed(canon[case['system']],sealed,accessions):raise ValueError('Sealed source forbidden')
        path=root/case['pdb'];xtc=root/case['xtc']
        if digest(path)!=case['pdb_sha256']:raise ValueError('Frozen static identity changed')
        ref=md.load_pdb(str(path));atoms=list(ref.topology.atoms)
        with md.open(str(xtc)) as reader:
            # Reads native frames0..200 only, all within permitted physical0..2ns.
            xyz,times,steps,box=reader.read(201)
        if len(xyz)!=201 or not np.allclose(times-times[0],np.arange(201)*10,atol=.01):raise ValueError('Prefix native physical clock mismatch')
        xyz=xyz[::10]
        structure=ops.Structure(xyz_nm=xyz,mass=np.array([a.element.mass if a.element else 1. for a in atoms]),
             residue_index=np.array([a.residue.index for a in atoms]),residue_name=np.array([a.residue.name for a in atoms]),
             atom_name=np.array([a.name for a in atoms]),chain_id=np.array([str(a.residue.chain.index) for a in atoms]),
             element=np.array([a.element.symbol if a.element else 'X' for a in atoms]))
        for q in case['queries']:
            row=dict(system=case['system'],replica=case['replica'],track=case['track'],query=q['id'],
                     native_prefix_indices=[0,200],native_prefix_ns=[float(times[0])/1000,float(times[-1])/1000],sampled_prefix_frames=21,
                     future_frame_access=False,dynamic_precision='float64',static_mapping_cost='Must be charged separately in later benchmark')
            nodes=[ops.atom(position=q['residue'],name=name) for name in q['atom_names']]
            target=ops.torsion(*nodes);values=ops.execute(target,structure)
            if values.shape!=(21,) or not np.isfinite(values).all():raise ValueError('Target program failed')
            remote=partners[case['system'],case['replica'],q['id']]['partners']
            if remote:
                programs=[ops.distance(ops.atom(position=q['residue'],name='CA'),ops.atom(position=r['residue'],name='CA')) for r in remote[:2]]
                aux=[ops.execute(p,structure) for p in programs]
                if any(v.shape!=(21,) or not np.isfinite(v).all() for v in aux):raise ValueError('Nonlocal distance program failed')
                row.update(auxiliary_executable=True,partner_residues=[r['residue'] for r in remote[:2]],target_history_control_executable=True,
                           equal_dynamic_storage_prototype=dict(target_only_history21_bytes=168,target_history20_plus_current_aux_bytes=168,
                               target_history20_plus_region_replacement_bytes=168 if len(aux)==2 else None),
                           region_replacement_executable=len(aux)==2,
                           wrong_region_control_status='NOT_CERTIFIED: two candidate partners may belong to the same physical region; geometry matching and static/compute cost contract not yet registered',
                           comparison_scope='Program executability and numeric dynamic-state bytes only; no predictive gain, exact budget parity or wrong-region validity inferred')
            else:row.update(auxiliary_executable=False,reason='No static nonlocal partner under frozen rule')
            rows.append(row)
    out=dict(schema='goal4.1-R-physical-expressiveness-v1',inputs={**{str(p):digest(p) for p in (configpath,coveragepath,canonpath,Path(__file__))},**sealed_hashes},
             code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),rows=rows,
             wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
             scientific_claim='Named variables and target-history controls are prefix-only executable; full equal-budget/wrong-region controls remain uncertified',
             predictive_models_fit_or_scored=0,gpu_experiments=0,downloads=0)
    (BASE/'atlas_expressiveness_v1.json').write_text(json.dumps(out,indent=2)+'\n')
    print(len(rows),'program audits;',sum(r['auxiliary_executable'] for r in rows),'nonlocal-variable queries; wall',out['wall_seconds'])


if __name__=='__main__':audit()
