"""Compatibility for published D2.7–D3.1 recordings after shared code changed."""

from hashlib import sha256
import json

# Verified against the D3.1 study archive. Pin each recording and the
# compatible reader's source hash. New runs must use their actual source.
READERS = {
    "d27": "90139c036f171caec5b3096c39ec23efe0997ed79b86eabd7d6aa6a8a743e832",
    "d28": "43e4b9893c7250789ee6daee9ada25aa6f0cbafc379af87d86e9323239cf9c00",
    "d29": "19c6a50a1eab2fb49c61e880456fe71991725de4ec68ca2f1de809be82e6831d",
    "d30": "d99248026601e547634bef575b30c68474ac2141f21dd63fe9f5d82fe3f4e82b",
    "d31": "9a7dbaddc8838f57d34022433e94e3bf19f311ad44180bd5e2bca65e5f115b5a",
    "confirm": "983353dc271bbf6af86daf55baa4662d2a178788dc096a451cf2738ae0d41294",
}
ARCHIVE = {
    "d27/first.json": "885aee56ffe90b749c1839bc5138a67a1dc3c49d1070cb658e2034066ba4e1bb",
    "d27/second.json": "475630d67661e505f718c9028d4d90225d395cfab26fd64050d50647fac4d07b",
    "d27/islands.json": "0d7bbacbb0f10db84c5128702b1bc47e939299607381b2d483afbc05f1f71ecd",
    "d28/first.json": "934014ee3484d1211e1b9fb48972ab6814066b8f78167586f2b2a6ad29a890cd",
    "d28/second.json": "261b6ac2da0e7720af1740a1be664dab68c6df48569c532bd6fd3995af92f62b",
    "d29/first.json": "ba5afa5b474afca3a2d6f36acf422581184dfccd8971b6c5e07a8b38d973a3d6",
    "d29/second.json": "5eedc9f9b0fe3d73dc995c986f4fb5afd0fc289975b9df27523e5318c2c626c7",
    "d30/first.json": "d09d320871b057b327f97236405d8426ee034838f3747b73ac041d368ff3bdef",
    "d30/second.json": "51811afbd5ff2bda0ed314ad11cb25654eb3a2d675d5edb729c2c7d940958757",
    "d31/first.json": "e5a54eea3d87001825f3985ded4dcf37d77ecd8692e36c935ee4baa397b53496",
    "d31/second.json": "0a3a1bbac3a97f80db294d6cd95481cd0db9b8ab41e0a9281ec21dd0c182c96e",
    "d31/confirm-first.json": "bfce653c39367a825c095829016f4837f6e8742ccfbd32db899f3dc2c77054b1",
    "d31/confirm-second.json": "273fffca038782da7950458df1a8624c5c0ba399f93f70fcef4c32e2804aedbc",
}


def matches_source(path, doc, current):
    if doc["metadata"]["source"] == current:
        return True
    study = path.parent.name
    key = study + "/" + path.name
    reader = "confirm" if path.name.startswith("confirm-") else study
    if current != READERS.get(reader) or key not in ARCHIVE:
        return False
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE[key]:
        return False
    # The caller may have edited its in-memory copy. Keep types distinct.
    return json.dumps(doc, allow_nan=False) == json.dumps(
        json.loads(raw), allow_nan=False
    )
