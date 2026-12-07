"""Compare sampled labels to native PDF class rasters; replay the pair and anchors."""
import argparse
import csv
import json
import hashlib
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

from compute import X, Y, DATA, config, seed, rule, initial, classify, HORIZON, ESCAPE, parallel, transverse

def write_json(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")

def field_comparison(g, ref):
    i=g['reference_index']
    fixed=ref[np.ix_(i,i)]
    labels=g['labels']
    rendered=np.where(np.abs(labels)==1,labels,0)
    match=rendered==fixed
    confusion={str(int(r)): {str(int(a)):int(np.count_nonzero((labels==a)&(fixed==r)))
                 for a in [-1,0,1,2,3]} for r in [-1,0,1]}
    return fixed, match, dict(samples=int(match.size),exact_matches=int(match.sum()),agreement=float(match.mean()),
                            mismatches=int((~match).sum()),confusion_ref_rows_raw_output_columns=confusion)

def gradient_test(x,y):
    theta=x*parallel+y*transverse
    a,b,c,d=theta
    u=np.sqrt(2.)*DATA["X"].ravel()
    h1,h2=np.tanh(u*a),np.tanh(u*b)
    residual=(h1*c+h2*d)/2-DATA["Y"].ravel()
    grad=np.array([np.mean(residual*c*u*(1-h1*h1)),np.mean(residual*d*u*(1-h2*h2)),np.mean(residual*h1),np.mean(residual*h2)])
    first,_=rule(seed, initial(np.empty((1,2))),jnp.array([[x,y]]),X,Y,0,config)
    first=np.concatenate([np.asarray(f).reshape(2) for f in first])
    err=np.max(np.abs(first-(theta-2.7*grad)))
    assert err<1e-12
    return float(err)

def replay_points(coords):
    # Re-execute one initialization at a time with original train_step on the host;
    # no fused 1,000-step loop, no shared trajectories, no cached field labels.
    first=jax.jit(lambda theta, xy:rule(seed,theta,xy,X,Y,0,config)[0])
    later=jax.jit(lambda theta, xy:rule(seed,theta,xy,X,Y,1,config)[0])
    results=[]
    for x,y in coords:
        xy=jnp.array([[x,y]])
        theta=first(initial(xy),xy)
        saw=False
        for t in range(1,HORIZON):
            theta=later(theta,xy)
            # Check every step; a later NaN alone is not positive escape evidence.
            obs=np.concatenate([np.asarray(k).ravel() for k in theta])
            peak=np.max(np.abs(obs))
            saw |= bool(np.isfinite(peak) and peak>ESCAPE)
        labels,pos,neg=classify(obs.reshape(1,4),np.array([saw]))
        finite=lambda v:float(v) if np.isfinite(v) else None
        results.append(dict(x=float(x),y=float(y),label=int(labels[0]),dplus=finite(pos[0]),
                            dminus=finite(neg[0]),observed_escape=saw,
                            final=[finite(v) for v in obs],
                            initial_theta=(x*parallel+y*transverse).tolist()))
    return results

def load_reference_masks(directory):
    """Verify both masks against the distributed extraction manifest before comparing."""
    manifest_path = Path(__file__).with_name("arxiv-v3-fig3-reference-manifest.json")
    manifest = json.loads(manifest_path.read_text())
    panels = {panel["panel"]: panel for panel in manifest["results"]}
    references = {}
    for name, letter in [("parent", "a"), ("inset", "b")]:
        filename = f"arxiv-v3-fig3{letter}-reference-outcomes.i8"
        expected = panels[f"3{letter}"]["sha256"][filename]
        raw = (directory / filename).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"{filename}: SHA-256 mismatch; expected {expected}, got {actual}")
        references[name] = np.frombuffer(raw, dtype="i1").reshape(1024, 1024), actual
    return references

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('fields',type=Path)
    parser.add_argument('references',type=Path)
    args=parser.parse_args()
    cpu=time.process_time()
    refs={}
    result={}
    files={}
    validated_masks = load_reference_masks(args.references)
    for name, (ref, ref_sha) in validated_masks.items():
        g=np.load(args.fields/(name+'.npz'),allow_pickle=False)
        files[name]=g
        fixed,match,r=field_comparison(g,ref)
        # Orientation control: reversing y must reduce correspondence.
        rev=np.mean(np.where(abs(g['labels'])==1,g['labels'],0)==fixed[::-1])
        assert rev<r['agreement']
        r['vertical_flip_control_agreement']=float(rev)
        r['reference_i8_sha256']=ref_sha
        refs[name]=fixed
        result[name]=r
        with (args.fields/(name+'-disagreements.csv')).open('w') as f:
            w=csv.writer(f)
            w.writerow(['row','col','row1024','col1024','x','y','reference','computed'])
            i=g['reference_index']
            for yy,xx in np.argwhere(~match):
                w.writerow([yy,xx,i[yy],i[xx],g['x'][xx],g['y'][yy],fixed[yy,xx],g['labels'][yy,xx]])
    # Horizontal adjacent samples, both reference-matched. Select the closest
    # such pair to the center of Fig. 3c's window, which lies inside panel b.
    g=files['inset']; field=g['labels']; ref=refs['inset']
    pairs=np.argwhere((field[:,1:]*field[:,:-1]==-1)&(field[:,1:]==ref[:,1:])&(field[:,:-1]==ref[:,:-1]))
    x=g['x'];y=g['y']
    pairs=sorted(pairs,key=lambda row:(float((.5*(x[row[1]]+x[row[1]+1])-2)**2+(y[row[0]]-1.4)**2),int(row[0]),int(row[1])))
    for rank,(row,col) in enumerate(pairs[:10]):
        twice=replay_points([(x[col],y[row]),(x[col+1],y[row])]*2)
        if [i['label'] for i in twice]==[int(field[row,col]),int(field[row,col+1])]*2:
            break
    else:
        raise RuntimeError("No reproducible adjacent opposite-label pair in first 10 candidates")
    p,q=twice[:2]
    assert twice[:2]==twice[2:]
    dist=float(np.linalg.norm(np.array(p['initial_theta'])-np.array(q['initial_theta'])))
    for k,point in enumerate([p,q]):
        point.update(col=int(col+k),row=int(row),source_col=int(g['reference_index'][col+k]),
                     source_row=int(g['reference_index'][row]),reference_label=int(ref[row,col+k]))
    pair=dict(panel="inset",selection="closest reference-matched, independently replaying horizontal opposite pair to Fig. 3c center (2,1.4), by midpoint",
              candidate_rank=rank+1,points=[p,q],duplicate_replay_same_final=True,axis_distance=float(x[col+1]-x[col]),
              four_weight_euclidean_distance=dist)
    write_json(args.fields/'pair.json',pair)
    controls=[]
    for panel,points in [('parent',[(0,0),(0,341),(341,0),(341,341),(158,179),(107,85)]),
                         ('inset',[(0,0),(341,341),(150,100),(220,190)])]:
        g=files[panel]; m=len(g['x'])-1
        idx=[(int(round(i*m/341)),int(round(j*m/341))) for i,j in points]
        outputs=replay_points([(g['x'][j],g['y'][i]) for i,j in idx])
        for (i,j),o in zip(idx,outputs):
            o.update(panel=panel,row=i,col=j,reference_label=int(refs[panel][i,j]),
                     grid_label=int(g['labels'][i,j]))
            controls.append(o)
    result.update(pair=pair,
                  anchor_controls=controls,
                  replay_summary={"compared":len(controls),"class_matches_grid":int(sum(o["label"]==o["grid_label"] for o in controls))},
                  check_analytic_one_step_max_abs_error=gradient_test(2.,1.4),
                  replay_method="Pinned train_step with one initialization per batch and 1000 separate host calls. Forward/gradient formula is also independently checked analytically at (2,1.4).",
                  verification_process_cpu_seconds=time.process_time()-cpu)
    write_json(args.fields/'verification.json',result)
    for name in ('parent','inset'):
        print(name,result[name])
    print('pair',json.dumps(pair))
    print('controls',result["replay_summary"])
if __name__=='__main__':
    main()
