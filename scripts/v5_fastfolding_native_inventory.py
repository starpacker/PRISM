"""Static native-reference correspondence; never select frames from target MD."""
import json
from pathlib import Path
import subprocess
import mdtraj as md
from Bio.SeqUtils import seq1
from scripts.v5_fastfolding_event_inventory import digest

MAP={'1FME':'1FME','2F4K':'2F4K','2JOF':'2JOF','2WAV':'2WXC','A3D':'2A3D','GTT':'2F21-2','NTL9':'2HBA-2','CLN025':'Chignolin'}


def main():
    base=Path('/liuyutian/folding/FoldFlow/data/native/processed')
    screen=Path('results/v5/fastfolding_events/static_screen_v1.json')
    script=base.parent.parent/'find_native.py'
    rows=[]
    for r in json.loads(screen.read_text())['trajectories']:
        p=base/(MAP[r['trajectory'].split('-')[0]]+'.pdb');ref=md.load_pdb(str(p))
        atoms=[a for a in ref.topology.atoms if a.name=='CA']
        sequence=''.join(seq1(a.residue.name,custom_map={'HSD':'H','HSE':'H','HSP':'H','HID':'H','HIE':'H','HIP':'H'}) for a in atoms)
        target=r['sequence'];exact=sequence==target
        rows.append(dict(trajectory=r['trajectory'],reference=str(p),reference_sha256=digest(p),sequence=sequence,
                         target_sequence=target,n_reference_models=ref.n_frames,
                         status='EXACT_STATIC_SEQUENCE_MATCH' if exact else 'SEQUENCE_VARIANT_REQUIRES_REGISTERED_MAPPING',
                         substitutions=[dict(index=i,reference=a,target=b) for i,(a,b) in enumerate(zip(sequence,target)) if a!=b],
                         reference_ca_nm=ref.xyz[0,[a.index for a in atoms]].tolist(),
                         note='Local experimental-reference candidate, not MD-minimum-RMSD frame. Exact sequence correspondence alone does not verify original experimental accession or conformational completeness.'))
    result=dict(code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                inputs={str(p):digest(p) for p in [screen,script,Path(__file__)]},trajectories=rows,
                min_rmsd_reference_excluded_reason='find_native.py searches target MD frames and copies a near-minimum-RMSD frame; do not use this outcome-dependent selection for coverage evaluation')
    Path('results/v5/fastfolding_events/native_inventory_v1.json').write_text(json.dumps(result,indent=2)+'\n')
    print([(r['trajectory'],r['status']) for r in rows])


if __name__=='__main__':main()
