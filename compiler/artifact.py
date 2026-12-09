"""PDX1 image directory and bitstream audit. All offsets are bytes from the file start."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import struct
import zlib

import numpy as np

from .idp_trellis_ref import unpack_super_tile_i8_ref
from .q6 import unpack_q6

MAGIC=b"PDXIDP1\0"
HEADER=struct.Struct("<8sIIQQ32s")
DIRECTORY=4096
DIRECTORY_CAP=131072
FILE_BYTES=3702685696
ARENA_BYTES=5169451008
ROOT=Path(__file__).resolve().parents[1]


def align(size,alignment=4096):
    return (size+alignment-1)//alignment*alignment


def layout(meta):
    approved=json.loads((ROOT/"docs/p0/arena.json").read_text())["slabs"]
    offsets={s["slab"]:s["offset"] for s in approved[:3]}
    offsets["SPINE"]=DIRECTORY+DIRECTORY_CAP
    for rec in meta["entries"]:
        slab=rec["slab"]
        off=align(offsets[slab])
        rec["offset"]=off
        if "rate" in rec:
            n,k=rec["shape"]
            tiles=(n//32)*(k//128)
            rec["scale_offset"]=off+tiles*rec["rate"]*128
            rec["length"]=tiles*(rec["rate"]*128+64)
        offsets[slab]=off+rec["length"]
    meta["slabs"]=[dict(s,used=align(offsets[s["slab"]])-s["offset"]) for s in approved[:3]]
    for s in meta["slabs"]:
        if s["used"]>s["bytes"]:
            raise ValueError(f"{s['slab']} over by {s['used']-s['bytes']} bytes")


def write_header(f,meta):
    directory=zlib.compress(json.dumps(meta,sort_keys=True,separators=(",",":")).encode(),9)
    capacity=meta.get("directory_capacity",DIRECTORY_CAP)
    if len(directory)>capacity: raise ValueError("PDX directory overflow")
    digest=hashlib.sha256(directory).digest()
    f.seek(0);f.write(HEADER.pack(MAGIC,1,len(directory),meta.get("file_bytes",FILE_BYTES),
                                  meta.get("arena_bytes",ARENA_BYTES),digest))
    f.seek(DIRECTORY);f.write(directory)
    return digest.hex()


def read_header(f):
    f.seek(0)
    magic,version,n,size,arena,digest=HEADER.unpack(f.read(HEADER.size))
    legacy=(size,arena)==(FILE_BYTES,ARENA_BYTES)
    capacity=DIRECTORY_CAP if legacy else 512*1024-DIRECTORY
    if magic!=MAGIC or version!=1 or not 0<n<=capacity or not size<=arena:
        raise ValueError("Unsupported PDX1 header")
    if os.fstat(f.fileno()).st_size!=size: raise ValueError("Wrong PDX1 length")
    f.seek(DIRECTORY); directory=f.read(n)
    if hashlib.sha256(directory).digest()!=digest: raise ValueError("Invalid PDX1 directory digest")
    meta=json.loads(zlib.decompress(directory))
    if not legacy:
        slabs=meta["slabs"]
        if ([s["slab"] for s in slabs]!=["SPINE","TRELLIS_TRUNK","BANDED_HEAD","HYBRID_STATE","SCRATCHPAD"]
                or meta["file_bytes"]!=size or meta["arena_bytes"]!=arena or meta["directory_capacity"]!=capacity
                or meta["model_descriptor"]["hidden_size"]%128 or slabs[0]["bytes"]<DIRECTORY+capacity):
            raise ValueError("Invalid model descriptor or slab directory")
        offset=0
        for slab in slabs:
            if slab["offset"]!=offset or slab["bytes"]<=0 or slab["bytes"]%4096:
                raise ValueError("Invalid PDX1 slab extent")
            offset+=slab["bytes"]
        if offset!=arena or slabs[3]["offset"]!=size: raise ValueError("Invalid PDX1 arena size")
    end=DIRECTORY+capacity
    for e in sorted(meta["entries"],key=lambda x:x["offset"]):
        start=e["offset"]
        if start%4096 or start<end or e["length"]<=0: raise ValueError("Invalid PDX1 extent")
        end=start+e["length"]
        if end>size: raise ValueError("PDX1 extent outside image")
        if not legacy and not any(s["slab"]==e["slab"] and s["offset"]<=start and end<=s["offset"]+s["bytes"]
                                  for s in slabs[:3]):
            raise ValueError("PDX1 entry outside its slab")
        if "rate" in e:
            n,k=e["shape"];rate=e["rate"];tiles=n//32*(k//128)
            if rate not in [*range(8,17),24] or k%128 or n%32 or (e["scale_offset"],e["length"])!=(start+tiles*128*rate,tiles*(128*rate+64)):
                raise ValueError("Invalid PDX1 super-tile layout")
    return meta


def arrays(path,e):
    n,k=e["shape"];r=e["rate"]; shape=(k//128,n//32)
    return (np.memmap(path,mode="r",offset=e["offset"],dtype="<u4",shape=(*shape,r,32)),
            np.memmap(path,mode="r",offset=e["scale_offset"],dtype="<f2",shape=(*shape,32)))


def audit_file(path,probe):
    with path.open("rb") as f: meta=read_header(f)
    records=[e for e in meta["entries"] if "rate" in e]
    rng=np.random.default_rng(0x50445831)
    # Include each eligible module and all four vocabulary bands. Choose remaining samples by weight.
    eligible=[i for i,e in enumerate(records) if e["slab"] in {"TRELLIS_TRUNK","BANDED_HEAD"}]
    if len(eligible)>256: raise ValueError("More modules than deterministic audit samples")
    counts=np.array([np.prod(records[i]["shape"])//4096 for i in eligible])
    choices=list(eligible)+list(rng.choice(eligible,256-len(eligible),p=counts/counts.sum()))
    spots=defaultdict(set)
    for i in choices:
        count=int(np.prod(records[i]["shape"])//4096)
        tile=int(rng.integers(count))
        while tile in spots[i]: tile=int(rng.integers(count))
        spots[i].add(tile)
    digest=hashlib.sha256();sample_digest=hashlib.sha256();tiles=weights=0; sampled=[]
    for i,e in enumerate(records):
        rate=e["rate"]
        words,_=arrays(path,e)
        words=words.reshape(-1,rate,32)
        for start in range(0,len(words),8192):
            batch=words[start:start+8192]
            cpu=unpack_q6(batch) if rate==24 else unpack_super_tile_i8_ref(batch,rate)
            gpu=probe("unpack",len(batch),batch,rate).view("i1").reshape(cpu.shape)
            if not np.array_equal(cpu,gpu): raise ValueError(f"Decode mismatch at {e['name']} starting tile {start}")
            digest.update(gpu)
            for t in sorted(spots[i]):
                if start<=t<start+len(batch):
                    sample_digest.update(gpu[t-start])
                    kb,nw=divmod(t,e["shape"][0]//32)
                    sampled.append(dict(name=e["name"],kb=kb,nw=nw))
            weights+=cpu.size; tiles+=len(batch)
    assert len(sampled)==256
    return dict(tiles=tiles,weights=weights,mismatches=0,all_i8_sha256=digest.hexdigest(),
                sample_sha256=sample_digest.hexdigest(),samples=sampled)
