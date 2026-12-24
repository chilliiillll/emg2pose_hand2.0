from p7 import *
out=Path("P8")
out.mkdir(exist_ok=True)
audit={}
for split in ("train","test"):
    path=P/(split+".pt")
    info,x,q=load(path)
    df=pd.DataFrame(info)
    users=set(df.user)
    assert users==sets["train" if split=="train" else "user"]
    assert df.groupby("user").size().eq(1 if split=="train" else 10).all()
    assert not df.duplicated(["filename","target_start"]).any()
    if split=="test":
        assert df.groupby(["user","generalization"]).size().eq(5).all()
    audit[split]=dict(users=sorted(users),sha256=digest(path))
    drives=t.cat([encode(b) for b in x.split(16)])
    assert drives.shape==(len(q),211,40)
    t.save((drives,q),out/(split+".pt"))
    df.to_csv(out/(split+".csv"),index=False)
audit["B1"]=digest(Path("glmd/B1/best.pt"))
audit["GLMD"]=digest(locked)
(out/"audit.json").write_text(json.dumps(audit,indent=2))
