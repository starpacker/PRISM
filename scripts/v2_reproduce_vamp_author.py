"""Reproduce published small-system VAMP mapping rankings using pinned upstream files."""
from argparse import ArgumentParser
from hashlib import sha1,sha256
import json
from pathlib import Path
from time import perf_counter
import requests

DEST=Path("results/benchmark/vamp_author_v1")
ASSETS=Path("runs/offline_assets/vamp_author_v1")
TREE="https://api.github.com/repos/ClementiGroup/cg-mapping/git/trees/HEAD?recursive=1"
BEFORE=21068
BUDGET=50_000_000


def get_known(url,relpath,tree_size=None,git_blob=None):
    """Acquire only after a bounded actual size is established by HEAD or upstream Git blob metadata."""
    ASSETS.mkdir(parents=True,exist_ok=True)
    target=ASSETS/relpath
    if target.is_file():return target
    ledger=DEST/"downloads.jsonl"
    entries=[json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
    headers={"Accept-Encoding":"identity"}
    with requests.head(url,headers=headers,timeout=20,allow_redirects=True) as h:
        h.raise_for_status()
        n=h.headers.get("Content-Length")
        head=int(n) if n is not None and int(n)>0 else None
    if head is not None and tree_size is not None and head!=tree_size:raise ValueError("HEAD and pinned blob sizes disagree")
    limit=tree_size if tree_size is not None else head
    if not limit or BEFORE+sum(r["actual"] for r in entries)+limit>BUDGET:raise ValueError("unverified size or content budget exceeded")
    with requests.get(url,headers=headers,stream=True,timeout=30) as response:
        response.raise_for_status()
        content=response.raw.read(limit+1,decode_content=False)
    cost=dict(url=url,path=str(target),head_bytes=head,tree_size=tree_size,verified_before=limit,actual=len(content),
              sha256=sha256(content).hexdigest(),git_blob=git_blob)
    with ledger.open("a") as f:f.write(json.dumps(cost,sort_keys=True)+"\n")
    if len(content)!=limit:raise ValueError("actual resource differs from previously confirmed size")
    if git_blob and sha1(f"blob {len(content)}\0".encode()+content).hexdigest()!=git_blob:
        raise ValueError("upstream content/metafile integrity mismatch")
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(content)
    return target


FIG2="https://cdn.ncbi.nlm.nih.gov/pmc/blobs/85e4/9951291/e7f0eb99cc97/oc2c01200_0002.jpg"


def acquire():
    frozen="561dac53ef99f0b0395f7039af51e52b4dc53281"
    tree=json.loads(get_known(TREE,"tree.json").read_text())
    if tree["sha"]!=frozen:raise ValueError("registered author tree no longer at HEAD; use the pinned Git tree URL")
    for e in tree["tree"]:
        name=e["path"]
        if e["type"]=="blob" and "__pycache__" not in name:
            get_known(f"https://raw.githubusercontent.com/ClementiGroup/cg-mapping/{frozen}/{name}",name,e["size"],e["sha"])
    get_known(FIG2,"fig2.jpg")


def freeze():
    from scripts.v2_benchmark_task_coverage import _write
    ledger=[json.loads(s) for s in (DEST/"downloads.jsonl").read_text().splitlines()]
    if any(sha256(Path(x["path"]).read_bytes()).hexdigest()!=x["sha256"] for x in ledger):raise ValueError("cached files changed")
    _write(DEST/"config.json",dict(author_commit="561dac53ef99f0b0395f7039af51e52b4dc53281",paper="10.1021/acscentsci.2c01200",
         metadata_and_asset_bytes=sum(x["actual"] for x in ledger),prior_download_bytes=BEFORE,
         reference_urls=[TREE,FIG2,"https://github.com/ClementiGroup/cg-mapping","https://pmc.ncbi.nlm.nih.gov/articles/PMC9951291/"],
         upstream_hashes={r["path"]:r["sha256"] for r in ledger},lagtime=100,dt=.001,deterministic=True,
         figure2=dict(beads=4,springs=[[1,10,1],[10,1,10]],mapping_order=["1:2","1:3","1:4","2:3","average(1,2):average(3,4)"],
             expected_winners=[2,4],pixel_tolerance=.006,
             digitization="Inspect five blue bar centers at x fractions .05,.185,.32,.453,.588. Find bottom-touching blue band and black axis centers at x=.02; uncertainty includes both bar border and antialiasing."),
         twoERL=dict(beads=40,groups=4,total_contiguous_partitions=9139,expected_author_notebook=[480,1.7619306088989939],tolerance=1e-10),
         scope="Quantitative Fig2 two regimes and 2ERL author notebook Fig3 N=4 including independent all-partition check. Author trace VAMP is calculated unchanged. 13-bead model trajectory Fig4 is a separate resource."))


def digitize():
    import numpy as np
    from PIL import Image
    px=np.array(Image.open(ASSETS/"fig2.jpg").convert("RGB"),dtype=int)
    height,width,_=px.shape
    black=px[:,int(.02*width)].max(axis=-1)<50
    axes=[]
    for loc in (.009,.447,.548,.986):
        near=np.arange(int((loc-.004)*height),int((loc+.004)*height)+1)
        found=near[black[near]]
        if not len(found):raise ValueError("unrecognized raster axis")
        axes.append(np.mean(found))
    panels=[]
    for top,bottom in zip(axes[::2],axes[1::2],strict=True):
        vals=[]
        for x in (.05,.185,.32,.453,.588):
            rgb=px[:,int(width*x)]
            blue=(rgb[:,2]>150)&(rgb[:,2]-rgb[:,0]>80)&(rgb[:,2]-rgb[:,1]>60)
            idx=np.flatnonzero(blue & (np.arange(height)>top) & (np.arange(height)<bottom))
            bands=np.split(idx,np.flatnonzero(np.diff(idx)>1)+1)
            band=max(bands,key=lambda b:b[-1])
            if bottom-band[-1]>9:raise ValueError("digitized blue band did not reach axis")
            # The data coordinate is centered on the gray horizontal stroke. The solid blue interior starts several pixels lower.
            col=rgb[:, :3]
            neutral=(col.min(axis=1)>65)&(col.min(axis=1)<240)&(col.max(axis=1)<250)
            upper=int(band[0])
            while upper>0 and neutral[upper-1]:upper-=1
            stroke_center=(upper+band[0]-1)/2 if upper<band[0] else float(band[0])
            vals.append(float((bottom-stroke_center)/(bottom-top)))
        panels.append(vals)
    return panels


def independent(matrix,maps,tau):
    import numpy as np
    from scipy.linalg import eigvalsh,null_space
    # Full-model translation is removed in the original Euclidean displacement subspace; rows average or pick atoms.
    vals,vecs=np.linalg.eigh(matrix)
    full=vecs[:,vals>1e-8]
    d=vals[vals>1e-8]
    c0=(full/d)@full.T
    ct=(full*(np.exp(-tau*d)/d))@full.T
    reduced=null_space(np.ones((1,maps[0].shape[0]))).T
    all_values=[]
    for m in maps:
        q=reduced@m
        spectrum=eigvalsh(q@ct@q.T,q@c0@q.T)
        all_values.append(float(spectrum.sum()))
    return np.array(all_values)


def author_compute():
    import sys
    import numpy as np
    from scripts.v2_benchmark_task_coverage import _write
    cfg=json.loads((DEST/"config.json").read_text())
    if any(sha256(Path(p).read_bytes()).hexdigest()!=h for p,h in cfg["upstream_hashes"].items()):
        raise ValueError("changed external source, data or raster")
    sys.path.insert(0,str((ASSETS/"methods").resolve()))
    from VAMPClass import VAMP
    from TicaTimescalesClass import TICA
    t=perf_counter()
    pixels=digitize()
    four=[]
    nlag=cfg["lagtime"];tau=nlag*cfg["dt"]
    for case,springs in enumerate(cfg["figure2"]["springs"]):
        diff=np.diff(np.eye(4),axis=0)
        matrix=diff.T@np.diag(springs)@diff
        pool=[]
        for kind in ("slice","average"):
            model=VAMP(matrix,n_beads=2,mapping=kind)
            model.compute_vamp(nlag)
            vals,_=model.return_vamp_scores()
            pool.extend(zip(model._mapping_matrices,(vals[j] for j in range(len(vals))),strict=True))
        maps=[np.eye(4)[[i,j]] for i,j in [(0,1),(0,2),(0,3),(1,2)]]
        maps.append(np.array([[.5,.5,0,0],[0,0,.5,.5]]))
        values=[float(next(score for m,score in pool if np.array_equal(m,g))) for g in maps]
        verified=independent(matrix,maps,tau)
        discrepancy=float(np.max(np.abs(verified-values)))
        plot_error=float(np.max(np.abs(np.asarray(pixels[case])-values)))
        if discrepancy>1e-10 or plot_error>cfg["figure2"]["pixel_tolerance"] or np.argmax(values)!=cfg["figure2"]["expected_winners"][case]:
            raise ValueError(f"published Fig2 ordering or values differed: {values=} {pixels=} {plot_error=}")
        four.append(dict(springs=springs,upstream=values,published_raster=pixels[case],independent=verified.tolist(),
                  rank=np.argsort(-np.asarray(values)).tolist(),max_raster_error=plot_error,max_independent_error=discrepancy))
    matrix=np.load(ASSETS/"examples/2erl-10A-kirchoff-matrix.npy",allow_pickle=False)
    model=VAMP(matrix,n_beads=4,mapping="average")
    model.compute_vamp(nlag)
    idx,best=model.return_optimal_vamp_score()
    scores=np.array(list(model.return_vamp_scores()[0].values()))
    maps=model._mapping_matrices
    verified=independent(matrix,maps,tau)
    optimal=cfg["twoERL"]["expected_author_notebook"]
    maxerr=float(np.max(np.abs(verified-scores)))
    if len(verified)!=9139 or idx!=optimal[0] or np.argmax(verified)!=idx or abs(best-optimal[1])>1e-10 or maxerr>1e-10:
        raise ValueError("2ERL independent analytic or upstream saved result mismatch")
    modes={}
    # Indices for the entropy and vibrational-power benchmarks come directly from the authors' saved example output.
    for name,M in (("full",np.eye(40)),("vamp",maps[idx]),("vibrational_power",maps[702]),("mapping_entropy",maps[3833]),
                   ("equal_blocks",np.kron(np.eye(4),np.ones((1,10))*.1))):
        c=TICA(kirchoff_matrix=matrix,n_beads=M.shape[0])
        c.compute_timescale_modes(M,nlag)
        modes[name]=np.asarray(c.return_timescales()[:3]).real.tolist()
    if max(abs(x/y-1) for x,y in zip(modes["vamp"],modes["full"],strict=True))>=max(abs(x/y-1) for x,y in zip(modes["vibrational_power"],modes["full"],strict=True)):
        raise ValueError("weaker reconstruction of slow modes than the published VP comparator")
    np.savez_compressed(DEST/"2erl_scores.npz",author=scores,independent=verified)
    _write(DEST/"summary.json",dict(figure2=four,twoERL=dict(candidates=len(scores),optimal_idx=int(idx),score=float(best),
          notebook_score=optimal[1],max_all_scores_error=maxerr,cuts=np.cumsum(np.count_nonzero(maps[idx],axis=1))[:-1].tolist(),
          top3_timescales_author_steps=modes),elapsed_s=perf_counter()-t,seed="analytical deterministic",failures=[]))


def metadata():
    get_known("https://zenodo.org/api/records/7576157","zenodo_7576157.json")
    get_known("https://github.com/ClementiGroup/cg-mapping/commits/main.atom","commits.atom")


def audit():
    from ast import literal_eval
    import sys
    import warnings
    import xml.etree.ElementTree as et
    import numpy as np
    from scripts.v2_benchmark_task_coverage import _write
    sys.path.insert(0,str((ASSETS/"methods").resolve()))
    from AnalyticalMappingEntropyClass import AME
    from VAMPClass import VAMP
    pinned="561dac53ef99f0b0395f7039af51e52b4dc53281"
    if et.parse(ASSETS/"commits.atom").find("{*}entry/{*}id").text.split("/")[-1]!=pinned:raise ValueError("could not verify pinned commit")
    results=json.loads((DEST/"summary.json").read_text())
    matrix=np.load(ASSETS/"examples/2erl-10A-kirchoff-matrix.npy",allow_pickle=False)
    example=json.loads((ASSETS/"examples/protein-2erl.ipynb").read_text())
    expected=literal_eval("".join(example["cells"][5]["outputs"][0]["data"]["text/plain"]))
    t=perf_counter()
    smap=AME(matrix,n_beads=4,mapping="average")
    # NumPy 2 removed the spelling used in the historical auxiliary entropy class.
    legacy_product=not hasattr(np,"product")
    if legacy_product:np.product=np.prod
    try:
        smap.compute_ame()
    finally:
        if legacy_product:del np.product
    vamp=VAMP(matrix,n_beads=4,mapping="average")
    vamp.compute_vamp(100)
    actual=[smap.return_optimal_ame_score(),smap.return_optimal_vp_score(),vamp.return_optimal_vamp_score()]
    # The entropy may have reflection-degenerate optima; this exact saved-matrix example also fixes the index.
    delta=[float(abs(v[1]-ref[1])) for v,ref in zip(actual,expected,strict=True)]
    if [v[0] for v in actual]!=[v[0] for v in expected] or max(delta)>1e-10:raise ValueError("upstream notebook auxiliary outputs did not agree")
    zr=json.loads((ASSETS/"zenodo_7576157.json").read_text())
    budget=[json.loads(line) for line in (DEST/"downloads.jsonl").read_text().splitlines()]
    if any(r["actual"]!=r["verified_before"] for r in budget):raise ValueError("unverified download extent")
    numerics=np.load(DEST/"2erl_scores.npz",allow_pickle=False)
    _write(DEST/"audit.json",dict(author_commit=pinned,source_files=len(budget),new_bytes=sum(r["actual"] for r in budget),
         total_project_bytes=BEFORE+sum(r["actual"] for r in budget),sha256_ledger=sha256((DEST/"downloads.jsonl").read_bytes()).hexdigest(),
         published_N4_notebook_saved=expected,audit_N4_author_classes=[[int(i),float(s)] for i,s in actual],
         max_abs_N4_saved_difference=max(delta),independent_all_partition_max_abs_delta=float(np.max(abs(numerics["author"]-numerics["independent"]))),
         numpy_version=np.__version__,numpy_product_alias_for_AME_only=legacy_product,elapsed_s=perf_counter()-t,
         published_figure4_files=[dict(name=f["key"],bytes=f["size"],checksum=f["checksum"],url=f["links"]["self"]) for f in zr["files"]],
         figure4_trajectory_downloaded=False,source="Zenodo record 7576157",
         scope="Official analytical core evaluated directly. Four-bead stored illustrative notebook imports an obsolete utility and displays legacy tuple keys; current pinned VAMP returns an integer mapping index. Match physical atom groups. Independent 2ERL stored notebook outputs and all VAMP scores additionally verified."))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=["acquire","freeze","compute","metadata","audit"])
    args=ap.parse_args()
    {"acquire":acquire,"freeze":freeze,"compute":author_compute,"metadata":metadata,"audit":audit}[args.stage]()
