"""Static-only transitive screening; no native trajectories or labels are opened."""
import json
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import tomllib
import h5py

from Bio.SeqUtils import seq1
from Bio import SeqIO


def read_cache(directory):
    metadata = json.loads((directory / "metadata.json").read_text())
    fasta = directory / "queries.fasta"
    checksum = digest(fasta)
    if checksum != metadata["query_fasta_sha256"]:
        raise ValueError("Static sequence FASTA changed")
    seqs = {r.id: str(r.seq) for r in SeqIO.parse(fasta, "fasta")}
    records = {r["protein_id"]: r["sequence_sha256"] for r in metadata["proteins"]}
    if set(seqs) != set(records) or any(sha256(s.encode()).hexdigest() != records[k] for k,s in seqs.items()):
        raise ValueError("Static sequence record mismatch")
    return seqs, checksum


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def pdb_sequence(p):
    lines = Path(p).read_text().splitlines()
    keys = [line[17:27] for line in lines if line.startswith('ATOM') and line[12:16] == ' CA ']
    return ''.join(seq1(key[:3], custom_map={'HSD':'H','HSE':'H','HSP':'H','HID':'H','HIE':'H','HIP':'H'}) for key in keys), keys


def main():
    start, cpu = time.perf_counter(), time.process_time()
    config = tomllib.loads(Path('configs/local.toml').read_text())
    canonical = Path('data/splits/global_canonical.json')
    roster = Path('results/benchmark/atlas_confirmation_roster_v1/config.json')
    provenance = Path('results/v5/fastfolding_audit_v1.json')
    rows = json.loads(canonical.read_text())['systems']
    cases = json.loads(roster.read_text())['cases']
    cache_dir = Path('/liuyutian/protein_jepa_frame/artifacts/ipa_gle_clean/local_msa_queries_seqcanon5298_v1')
    cached, cached_digest = read_cache(cache_dir)
    sequences, parents, groups, pdbs, inputs = {}, {}, {}, {}, {}
    missing_sequences = []
    def root(a):
        while parents[a] != a:
            parents[a] = parents[parents[a]]
            a = parents[a]
        return a
    def union(a,b):
        parents[root(b)] = root(a)
    for row in rows:
        key = row['dataset'] + ':' + row['system']
        if row['dataset'] == 'mdCATH':
            seq = cached.get(row['system'])
            if seq is None:
                p = Path(config['paths']['mdcath']) / ('mdcath_dataset_'+row['system']+'.h5')
                with h5py.File(p, 'r') as handle:
                    if handle.attrs.get('layout') != 'mdcath-only-protein-v1.0' or len(handle) != 1:
                        raise ValueError('Unexpected HDF5 layout')
                    g = handle[next(iter(handle))]
                    content = g['pdbProteinAtoms'][()].decode()
                    records = [line for line in content.splitlines() if line.startswith(('ATOM  ','HETATM'))]
                    if len(records) != g.attrs['numProteinAtoms']:
                        raise ValueError('Topology atom count mismatch')
                    keys = [(line[72:76].strip(),line[21:22],line[22:27].strip()) for line in records]
                    residues = [line[17:20].strip() for i,line in enumerate(records) if i == 0 or keys[i] != keys[i-1]]
                    if len(residues) != g.attrs['numResidues']:
                        raise ValueError('Topology residue count mismatch')
                    seq = ''.join(seq1(r,custom_map={'HSD':'H','HSE':'H','HSP':'H','HID':'H','HIE':'H','HIP':'H'}) for r in residues)
                inputs[str(p)+':pdbProteinAtoms'] = sha256(content.encode()).hexdigest()
        else:
            p = Path(config['paths']['atlas']) / row['system'] / (row['system']+'.pdb')
            seq, _ = pdb_sequence(p)
            inputs[str(p)] = digest(p)
        if seq and sha256(seq.encode()).hexdigest() != row['seq_hash']:
            raise ValueError('Canonical sequence changed: '+key)
        sequences[key], parents[key] = seq,key
        for table,value in ((groups,row['cluster']),(pdbs,row['system'][:4].lower())):
            if value in table: union(key,table[value])
            else: table[value] = key
    folding = []
    for name,row in sorted(json.loads(provenance.read_text()).items()):
        p = Path(row['source']) / (name+'_ref.pdb')
        seq,keys = pdb_sequence(p)
        key = 'FastFolding:'+name
        sequences[key],parents[key] = seq,key
        inputs[str(p)] = digest(p)
        folding.append(dict(key=key,trajectory=name,sequence=seq,residue_keys=keys,reference_path=str(p)))
    keys = sorted(sequences)
    exact = []
    # Explicit identity/substring and accession safeguards supplement MMseqs.
    for f in folding:
        a=f['key']; accession=f['trajectory'].split('-')[0].lower()
        for b in keys:
            if a==b or not sequences[b]: continue
            if (sequences[a] in sequences[b] or sequences[b] in sequences[a]
                    or b.split(':',1)[1].split('-')[0].split('_')[0].lower()==accession):
                exact.append([a,b]); union(a,b)
    binary=config['groups']['mmseqs']
    options=['--cov-mode','0','-c',str(config['groups']['coverage']),
             '--min-seq-id',str(config['groups']['identity']),'-s','7.0',
             '--max-seqs',str(len(keys)),'--threads','4',
             '--format-output','query,target,pident,qcov,tcov,evalue']
    with TemporaryDirectory(prefix='prism-v5-static-') as tmp:
        base=Path(tmp)
        # Query all FastFolding references against the full canonical index and each other.
        (base/'query.fa').write_text(''.join(f'>{f["key"]}\n{sequences[f["key"]]}\n' for f in folding))
        (base/'target.fa').write_text(''.join(f'>{k}\n{sequences[k]}\n' for k in keys if sequences[k]))
        subprocess.run([binary,'easy-search','query.fa','target.fa','hits.tsv','tmp',*options],cwd=base,check=True,stdout=subprocess.DEVNULL)
        hits=(base/'hits.tsv').read_text()
    for line in hits.splitlines():
        a,b,*_=line.split('\t'); union(a,b)
    sealed={d+':'+s for c in cases for d,s in c['members']}
    for f in folding:
        connected=sorted(k for k in keys if root(k)==root(f['key']))
        f.update(component_members=connected, sealed_members=sorted(sealed.intersection(connected)))
        f['dynamic_access']='QUARANTINED' if f['sealed_members'] else ('BLOCKED_INCOMPLETE_STATIC_SCREEN' if missing_sequences else 'DEVELOPMENT_AUDIT_ONLY')
        f['role_reason']='No unseen-protein or independent-replica inference is established by this inventory'
    result=dict(stage='STATIC_SOURCE_SCREEN', code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                inputs={**inputs, str(canonical):digest(canonical),str(roster):digest(roster),str(provenance):digest(provenance),
                        str(cache_dir/'queries.fasta'):cached_digest, str(Path(__file__)):digest(__file__)},
                mmseqs_version=subprocess.check_output([binary,'version'],text=True).strip(),
                missing_sequences=missing_sequences,complete=not missing_sequences,
                search_options=options,hits_tsv=hits,exact_edges=exact,trajectories=folding,
                coordinate_trajectories_opened=False,confirmation_outcomes_opened=False,
                wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
                downloaded_bytes=0,gpu_hours=0)
    dest=Path('results/v5/fastfolding_events/static_screen_v1.json')
    dest.write_text(json.dumps(result,indent=2)+'\n')
    print([(f['trajectory'],f['dynamic_access']) for f in folding])
    print('wall seconds',result['wall_seconds'])


if __name__=='__main__': main()
