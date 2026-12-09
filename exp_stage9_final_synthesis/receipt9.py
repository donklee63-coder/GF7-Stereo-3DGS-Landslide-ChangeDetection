"""Hash the inputs used by S9 without exporting raw paths or images."""
from common9 import *
import io8,shutil
inputs=[S8/"physical_camera_fit.json",S8/"collar_tracks.csv",S8/"collar_selection.npz",S8/"candidate_dod_overlay_8.csv",S8/"DoD_physical_T2_minus_T1.tif",S7/"centers_7.json",S7/"block_ownership.npy",S7/"new_block_camera_ownership.npz",io8.B4/"radiometry.json",io8.B4/"prepared_ground.npz",io8.B4/"reconstruction/shared_final.pt",io8.B4/"reconstruction/prepare/dataset.npz",io8.B4/"reconstruction/prepare/scene.json",io8.S6/"outputs/sites.json"]
inputs+=list((io8.S6/"outputs/injections").glob("*.npz"))+list((io8.S6B/"injections").glob("*.npz"))
hashes={p.relative_to(D.parent).as_posix():io8.sha(p) for p in inputs}
b=read(io8.B4/"camera_bundle_4b.json")
for k,v in b["views"].items():
    for tag,path,key in [("PAN","image","image_sha256"),("RPC","source_rpc","rpc_sha256")]:
        assert io8.sha(v[path])==v[key]
        hashes[k+"/"+tag]=v[key]
hashes["reference_DEM"]=io8.sha(b["reference_dem"])
prior=read(S8/"physical_camera_fit.json")["optimizer"]["coeff"]
assert prior==read(D/"camera9.json")["coeff"]
save("input_receipt.json",dict(source_sha256=hashes,prior_coeff=prior,crs="EPSG:32648",ellipsoidal_height=True))
shutil.copyfile(S8/"collar_tracks.csv",D/"archive_observations.csv")
